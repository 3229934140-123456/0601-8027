"""
数据库连接池实现

核心特性：
- 分层探活机制，平衡性能与可靠性
- 假死连接自动识别与静默替换
- 竞态条件容错处理
- 后台空闲连接清理
"""

import time
import threading
import queue
import logging
from contextlib import contextmanager
from typing import Optional, Callable, Any

logger = logging.getLogger(__name__)


class PooledConnection:
    """池化连接包装类，跟踪连接的元数据"""

    __slots__ = (
        'conn',
        'last_used_time',
        'last_validated_time',
        'is_available',
        'creation_time',
        'use_count',
    )

    def __init__(self, conn):
        self.conn = conn
        self.last_used_time = time.time()
        self.last_validated_time = time.time()
        self.is_available = True
        self.creation_time = time.time()
        self.use_count = 0

    def mark_borrowed(self):
        """标记为已借出"""
        self.is_available = False
        self.use_count += 1
        self.last_used_time = time.time()

    def mark_returned(self):
        """标记为已归还"""
        self.is_available = True
        self.last_used_time = time.time()

    def idle_seconds(self) -> float:
        """获取空闲时长（秒）"""
        return time.time() - self.last_used_time

    def age_seconds(self) -> float:
        """获取连接年龄（秒）"""
        return time.time() - self.creation_time


class ConnectionPool:
    """
    数据库连接池

    探活策略：
    1. 借出时：仅当空闲时间 > validation_timeout 时才探活
    2. 归还时：轻量探活，坏连接直接销毁不回池
    3. 后台：定期扫描，超长空闲连接直接淘汰
    4. 兜底：首次 SQL 失败时自动重试（处理竞态）
    """

    def __init__(
        self,
        connection_factory: Callable[[], Any],
        validation_query: str = "SELECT 1",
        min_idle: int = 2,
        max_size: int = 10,
        idle_timeout: float = 300.0,
        validation_timeout: float = 30.0,
        max_lifetime: float = 1800.0,
        background_cleanup_interval: float = 60.0,
        connection_timeout: float = 5.0,
    ):
        """
        初始化连接池

        Args:
            connection_factory: 创建新连接的工厂函数
            validation_query: 探活查询语句
            min_idle: 最小空闲连接数
            max_size: 最大连接数
            idle_timeout: 空闲连接超时时间（秒），超过此时间的空闲连接可能被清理
            validation_timeout: 探活超时阈值（秒），空闲超过此时间的连接借出时需要探活
            max_lifetime: 连接最大存活时间（秒），超过后强制重建
            background_cleanup_interval: 后台清理线程运行间隔（秒）
            connection_timeout: 获取连接超时时间（秒）
        """
        if min_idle < 0:
            raise ValueError("min_idle must be >= 0")
        if max_size <= 0:
            raise ValueError("max_size must be > 0")
        if min_idle > max_size:
            raise ValueError("min_idle must be <= max_size")

        self._connection_factory = connection_factory
        self._validation_query = validation_query
        self._min_idle = min_idle
        self._max_size = max_size
        self._idle_timeout = idle_timeout
        self._validation_timeout = validation_timeout
        self._max_lifetime = max_lifetime
        self._background_cleanup_interval = background_cleanup_interval
        self._connection_timeout = connection_timeout

        self._pool: list[PooledConnection] = []
        self._lock = threading.Lock()
        self._available = threading.Condition(self._lock)
        self._total_connections = 0
        self._closed = False

        self._cleanup_thread: Optional[threading.Thread] = None
        self._stop_cleanup = threading.Event()

        self._init_min_idle_connections()
        self._start_background_cleanup()

    def _init_min_idle_connections(self):
        """初始化最小空闲连接数"""
        for _ in range(self._min_idle):
            try:
                self._add_connection()
            except Exception as e:
                logger.warning(f"Failed to initialize idle connection: {e}")

    def _add_connection(self) -> Optional[PooledConnection]:
        """
        创建并添加一个新连接到池中

        Returns:
            创建的 PooledConnection，如果达到上限则返回 None
        """
        if self._total_connections >= self._max_size:
            return None

        try:
            conn = self._connection_factory()
            pooled = PooledConnection(conn)
            self._pool.append(pooled)
            self._total_connections += 1
            logger.debug(f"Added new connection, total: {self._total_connections}")
            return pooled
        except Exception as e:
            logger.error(f"Failed to create connection: {e}")
            raise

    def _validate_connection(self, pooled: PooledConnection) -> bool:
        """
        验证连接是否健康

        使用探测查询验证连接有效性。
        注意：这里不做任何加锁，由调用方保证并发安全。

        Args:
            pooled: 待验证的池化连接

        Returns:
            True 表示连接健康，False 表示连接已失效
        """
        try:
            cursor = pooled.conn.cursor()
            cursor.execute(self._validation_query)
            cursor.fetchone()
            cursor.close()
            pooled.last_validated_time = time.time()
            return True
        except Exception as e:
            logger.debug(f"Connection validation failed: {e}")
            return False

    def _is_need_validation(self, pooled: PooledConnection) -> bool:
        """
        判断连接是否需要探活

        策略：空闲时间超过 validation_timeout 才需要探活
        """
        return pooled.idle_seconds() > self._validation_timeout

    def _is_expired(self, pooled: PooledConnection) -> bool:
        """
        判断连接是否已过期（超长空闲或超过最大存活时间）
        """
        if pooled.age_seconds() > self._max_lifetime:
            return True
        if pooled.idle_seconds() > self._idle_timeout:
            return True
        return False

    def _remove_connection(self, pooled: PooledConnection):
        """
        从池中移除并关闭连接

        调用方需持有锁
        """
        try:
            self._pool.remove(pooled)
            self._total_connections -= 1
        except ValueError:
            pass

        try:
            pooled.conn.close()
        except Exception as e:
            logger.debug(f"Error closing connection: {e}")

        logger.debug(f"Removed connection, total: {self._total_connections}")

    def get_connection(self, timeout: Optional[float] = None) -> Any:
        """
        从连接池获取一个连接

        策略：
        1. 优先复用空闲连接
        2. 对空闲时间较长的连接先探活再借出
        3. 探活失败的连接静默销毁并重建
        4. 没有空闲连接且未达上限时创建新连接
        5. 达到上限时等待

        Args:
            timeout: 获取连接的超时时间（秒），默认使用初始化时的配置

        Returns:
            数据库连接对象

        Raises:
            TimeoutError: 超时未获取到连接
            RuntimeError: 连接池已关闭
        """
        if self._closed:
            raise RuntimeError("Connection pool is closed")

        timeout = timeout if timeout is not None else self._connection_timeout
        deadline = time.time() + timeout

        with self._lock:
            while True:
                pooled = self._try_get_available_connection()
                if pooled is not None:
                    return pooled.conn

                if self._total_connections < self._max_size:
                    pooled = self._add_connection()
                    if pooled is not None:
                        pooled.mark_borrowed()
                        return pooled.conn

                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Could not get connection within {timeout}s, "
                        f"total: {self._total_connections}, max: {self._max_size}"
                    )

                self._available.wait(remaining)

    def _try_get_available_connection(self) -> Optional[PooledConnection]:
        """
        尝试获取一个可用的空闲连接

        策略：
        - 遍历空闲连接，找到第一个不需要探活或探活通过的连接
        - 探活失败的连接立即销毁
        - 调用方需持有锁

        Returns:
            可用的 PooledConnection，没有则返回 None
        """
        expired_to_remove = []

        for pooled in self._pool:
            if not pooled.is_available:
                continue

            if self._is_expired(pooled):
                expired_to_remove.append(pooled)
                continue

            need_validation = self._is_need_validation(pooled)

            if not need_validation:
                pooled.mark_borrowed()
                return pooled

            is_valid = self._validate_connection(pooled)
            if is_valid:
                pooled.mark_borrowed()
                return pooled
            else:
                expired_to_remove.append(pooled)

        for expired in expired_to_remove:
            self._remove_connection(expired)

        return None

    def release_connection(self, conn: Any):
        """
        归还连接到连接池

        策略：
        - 归还时做轻量探活，确保连接仍然可用
        - 探活失败的连接直接销毁，不回池
        - 如果连接池已关闭，则直接关闭连接

        Args:
            conn: 要归还的连接对象
        """
        if self._closed:
            try:
                conn.close()
            except Exception:
                pass
            return

        with self._lock:
            pooled = self._find_pooled_connection(conn)
            if pooled is None:
                logger.warning("Released connection not found in pool, closing it")
                try:
                    conn.close()
                except Exception:
                    pass
                return

            if not self._validate_connection(pooled):
                logger.debug("Returned connection failed validation, destroying it")
                self._remove_connection(pooled)
                self._available.notify()
                return

            pooled.mark_returned()
            self._available.notify()

    def _find_pooled_connection(self, conn: Any) -> Optional[PooledConnection]:
        """根据原始连接查找池化连接对象"""
        for pooled in self._pool:
            if pooled.conn is conn:
                return pooled
        return None

    @contextmanager
    def connection(self, timeout: Optional[float] = None):
        """
        上下文管理器形式获取连接，自动归还

        用法：
            with pool.connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT 1")

        Args:
            timeout: 获取连接超时时间
        """
        conn = self.get_connection(timeout=timeout)
        try:
            yield conn
        except Exception as e:
            if self._is_connection_error(e):
                self._handle_connection_error(conn)
            else:
                self.release_connection(conn)
            raise
        else:
            self.release_connection(conn)

    def _handle_connection_error(self, conn: Any):
        """
        处理使用过程中出现的连接错误

        当连接在使用过程中出错时，很可能是假死连接，
        直接销毁而不是归还池中。
        """
        with self._lock:
            pooled = self._find_pooled_connection(conn)
            if pooled is not None:
                self._remove_connection(pooled)
                self._available.notify()

    def execute_with_retry(
        self,
        operation: Callable[[Any], Any],
        max_retries: int = 1,
    ) -> Any:
        """
        带重试的 SQL 执行（兜底机制，处理竞态）

        这是应对"探活那一刻连接恰好被关闭"竞态的核心兜底：
        如果第一次执行因连接问题失败，自动获取新连接重试一次。
        连接错误时坏连接永远销毁，不会放回池中。

        Args:
            operation: 接收连接参数，执行 SQL 的函数
            max_retries: 最大重试次数（默认 1 次）

        Returns:
            操作结果
        """
        last_exception = None

        for attempt in range(max_retries + 1):
            conn = self.get_connection()
            try:
                result = operation(conn)
            except Exception as e:
                last_exception = e
                is_connection_error = self._is_connection_error(e)

                if is_connection_error:
                    logger.warning(
                        f"Connection error on attempt {attempt + 1}: {e}"
                    )
                    self._handle_connection_error(conn)

                    if attempt < max_retries:
                        continue
                    else:
                        raise
                else:
                    self.release_connection(conn)
                    raise
            else:
                self.release_connection(conn)
                return result

        raise last_exception  # type: ignore

    def _is_connection_error(self, exception: Exception) -> bool:
        """
        判断异常是否为连接相关错误

        不同数据库驱动的错误类型不同，这里做通用判断。
        实际使用时可根据具体驱动优化。
        """
        error_msg = str(exception).lower()
        connection_error_keywords = [
            'connection',
            'closed',
            'reset',
            'broken pipe',
            'lost',
            'timeout',
            'refused',
            'aborted',
            'disconnected',
        ]
        return any(keyword in error_msg for keyword in connection_error_keywords)

    def _start_background_cleanup(self):
        """启动后台清理线程"""
        if self._background_cleanup_interval <= 0:
            return

        self._cleanup_thread = threading.Thread(
            target=self._background_cleanup_loop,
            name="connection-pool-cleanup",
            daemon=True,
        )
        self._cleanup_thread.start()

    def _background_cleanup_loop(self):
        """后台清理主循环"""
        while not self._stop_cleanup.is_set():
            try:
                self._cleanup_expired_connections()
                self._ensure_min_idle()
            except Exception as e:
                logger.error(f"Background cleanup error: {e}")

            self._stop_cleanup.wait(self._background_cleanup_interval)

    def _cleanup_expired_connections(self):
        """清理过期的空闲连接"""
        with self._lock:
            if self._closed:
                return

            expired = []
            available_count = sum(1 for p in self._pool if p.is_available)

            for pooled in self._pool:
                if not pooled.is_available:
                    continue

                if available_count <= self._min_idle:
                    if pooled.idle_seconds() > self._idle_timeout:
                        if self._validate_connection(pooled):
                            pooled.last_validated_time = time.time()
                            continue
                        else:
                            expired.append(pooled)
                            available_count -= 1
                    continue

                if self._is_expired(pooled):
                    expired.append(pooled)
                    available_count -= 1

            for pooled in expired:
                self._remove_connection(pooled)

            if expired:
                self._available.notify_all()

    def _ensure_min_idle(self):
        """确保最小空闲连接数"""
        with self._lock:
            if self._closed:
                return

            available_count = sum(1 for p in self._pool if p.is_available)
            needed = self._min_idle - available_count

            for _ in range(needed):
                if self._total_connections >= self._max_size:
                    break
                try:
                    self._add_connection()
                except Exception as e:
                    logger.warning(f"Failed to create idle connection: {e}")
                    break

    def close(self):
        """关闭连接池，释放所有连接"""
        if self._closed:
            return

        self._closed = True
        self._stop_cleanup.set()

        with self._lock:
            for pooled in list(self._pool):
                try:
                    pooled.conn.close()
                except Exception as e:
                    logger.debug(f"Error closing connection: {e}")

            self._pool.clear()
            self._total_connections = 0
            self._available.notify_all()

        if self._cleanup_thread and self._cleanup_thread.is_alive():
            self._cleanup_thread.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    @property
    def size(self) -> int:
        """当前总连接数"""
        with self._lock:
            return self._total_connections

    @property
    def idle_count(self) -> int:
        """空闲连接数"""
        with self._lock:
            return sum(1 for p in self._pool if p.is_available)

    @property
    def active_count(self) -> int:
        """活跃（借出）连接数"""
        with self._lock:
            return sum(1 for p in self._pool if not p.is_available)

    def get_stats(self) -> dict:
        """获取连接池统计信息"""
        with self._lock:
            return {
                'total': self._total_connections,
                'idle': sum(1 for p in self._pool if p.is_available),
                'active': sum(1 for p in self._pool if not p.is_available),
                'max_size': self._max_size,
                'min_idle': self._min_idle,
                'closed': self._closed,
            }
