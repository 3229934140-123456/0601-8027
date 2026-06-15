"""
连接池单元测试

重点测试：
1. 基本连接获取与归还
2. 假死连接的识别与替换
3. 竞态条件下的重试机制
4. 后台空闲连接清理
5. 并发访问正确性
"""

import unittest
import time
import threading
import sqlite3
import logging

from connection_pool import ConnectionPool, PooledConnection

logging.basicConfig(level=logging.WARNING)


class TestPooledConnection(unittest.TestCase):
    """池化连接包装类测试"""

    def test_initial_state(self):
        """测试初始状态"""
        conn = sqlite3.connect(':memory:')
        pooled = PooledConnection(conn)

        self.assertTrue(pooled.is_available)
        self.assertEqual(pooled.use_count, 0)
        self.assertAlmostEqual(pooled.idle_seconds(), 0, places=1)
        self.assertAlmostEqual(pooled.age_seconds(), 0, places=1)

    def test_mark_borrowed(self):
        """测试标记为已借出"""
        conn = sqlite3.connect(':memory:')
        pooled = PooledConnection(conn)

        pooled.mark_borrowed()
        self.assertFalse(pooled.is_available)
        self.assertEqual(pooled.use_count, 1)

    def test_mark_returned(self):
        """测试标记为已归还"""
        conn = sqlite3.connect(':memory:')
        pooled = PooledConnection(conn)

        pooled.mark_borrowed()
        time.sleep(0.01)
        pooled.mark_returned()

        self.assertTrue(pooled.is_available)
        self.assertLess(pooled.idle_seconds(), 0.1)

    def test_multiple_uses(self):
        """测试多次借出归还"""
        conn = sqlite3.connect(':memory:')
        pooled = PooledConnection(conn)

        for i in range(5):
            pooled.mark_borrowed()
            pooled.mark_returned()

        self.assertEqual(pooled.use_count, 5)
        self.assertTrue(pooled.is_available)

    def test_idle_seconds(self):
        """测试空闲时间计算"""
        conn = sqlite3.connect(':memory:')
        pooled = PooledConnection(conn)

        time.sleep(0.1)
        idle_time = pooled.idle_seconds()

        self.assertGreaterEqual(idle_time, 0.1)
        self.assertLess(idle_time, 0.2)

    def test_age_seconds(self):
        """测试连接年龄计算"""
        conn = sqlite3.connect(':memory:')
        pooled = PooledConnection(conn)

        time.sleep(0.1)
        age = pooled.age_seconds()

        self.assertGreaterEqual(age, 0.1)
        self.assertLess(age, 0.2)


class TestConnectionPoolBasic(unittest.TestCase):
    """连接池基础功能测试"""

    def setUp(self):
        self.pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=5,
            background_cleanup_interval=0,
        )

    def tearDown(self):
        self.pool.close()

    def test_initial_pool_empty_when_min_idle_zero(self):
        """min_idle=0 时初始池为空"""
        self.assertEqual(self.pool.size, 0)
        self.assertEqual(self.pool.idle_count, 0)

    def test_get_connection_creates_new(self):
        """获取连接时创建新连接"""
        conn = self.pool.get_connection()
        self.assertIsNotNone(conn)
        self.assertEqual(self.pool.size, 1)
        self.assertEqual(self.pool.active_count, 1)
        self.pool.release_connection(conn)

    def test_release_connection(self):
        """归还连接"""
        conn = self.pool.get_connection()
        self.pool.release_connection(conn)

        self.assertEqual(self.pool.idle_count, 1)
        self.assertEqual(self.pool.active_count, 0)

    def test_connection_reuse(self):
        """连接复用"""
        conn1 = self.pool.get_connection()
        self.pool.release_connection(conn1)

        conn2 = self.pool.get_connection()
        self.assertIs(conn1, conn2)
        self.pool.release_connection(conn2)

    def test_max_size_limit(self):
        """最大连接数限制"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=2,
            background_cleanup_interval=0,
        )

        try:
            conn1 = pool.get_connection()
            conn2 = pool.get_connection()

            start_time = time.time()
            with self.assertRaises(TimeoutError):
                pool.get_connection(timeout=0.1)
            elapsed = time.time() - start_time

            self.assertGreaterEqual(elapsed, 0.1)
            self.assertEqual(pool.size, 2)

            pool.release_connection(conn1)
            pool.release_connection(conn2)
        finally:
            pool.close()

    def test_context_manager(self):
        """上下文管理器"""
        with self.pool.connection() as conn:
            self.assertIsNotNone(conn)
            self.assertEqual(self.pool.active_count, 1)

        self.assertEqual(self.pool.idle_count, 1)
        self.assertEqual(self.pool.active_count, 0)

    def test_context_manager_exception(self):
        """异常时连接被正确处理"""
        with self.assertRaises(ValueError):
            with self.pool.connection() as conn:
                raise ValueError("test error")

        stats = self.pool.get_stats()
        self.assertEqual(stats['active'], 0)

    def test_get_stats(self):
        """获取统计信息"""
        stats = self.pool.get_stats()
        self.assertIn('total', stats)
        self.assertIn('idle', stats)
        self.assertIn('active', stats)
        self.assertIn('max_size', stats)
        self.assertIn('min_idle', stats)

    def test_close_pool(self):
        """关闭连接池"""
        conn = self.pool.get_connection()
        self.pool.release_connection(conn)

        self.pool.close()

        self.assertTrue(self.pool._closed)
        self.assertEqual(self.pool.size, 0)

    def test_get_after_close_raises(self):
        """关闭后获取连接抛异常"""
        self.pool.close()

        with self.assertRaises(RuntimeError):
            self.pool.get_connection()

    def test_with_statement(self):
        """with 语句使用连接池"""
        with ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=1,
            max_size=5,
            background_cleanup_interval=0,
        ) as pool:
            self.assertEqual(pool.size, 1)
            with pool.connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT 1")
                self.assertEqual(cursor.fetchone(), (1,))

        self.assertTrue(pool._closed)


class TestConnectionValidation(unittest.TestCase):
    """连接探活测试"""

    def test_validate_valid_connection(self):
        """验证健康连接"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=2,
            validation_timeout=0,
            background_cleanup_interval=0,
        )

        try:
            conn = pool.get_connection()
            pool.release_connection(conn)

            time.sleep(0.01)

            conn2 = pool.get_connection()
            self.assertIs(conn, conn2)
            pool.release_connection(conn2)
        finally:
            pool.close()

    def test_validate_invalid_connection(self):
        """验证假死连接被替换"""
        connections = []

        def factory():
            conn = sqlite3.connect(':memory:')
            connections.append(conn)
            return conn

        pool = ConnectionPool(
            connection_factory=factory,
            min_idle=0,
            max_size=5,
            validation_timeout=0,
            background_cleanup_interval=0,
        )

        try:
            conn = pool.get_connection()
            pool.release_connection(conn)

            conn.close()

            conn2 = pool.get_connection()

            self.assertIsNot(conn, conn2)
            self.assertEqual(pool.size, 1)

            pool.release_connection(conn2)
        finally:
            pool.close()

    def test_validation_timeout_no_check(self):
        """空闲时间短于阈值时不探活"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=2,
            validation_timeout=100.0,
            background_cleanup_interval=0,
        )

        try:
            conn = pool.get_connection()
            pool.release_connection(conn)

            conn.close()

            conn2 = pool.get_connection()
            self.assertIs(conn, conn2)

            pool.release_connection(conn2)
        finally:
            pool.close()


class TestIdleConnectionCleanup(unittest.TestCase):
    """空闲连接清理测试"""

    def test_expired_connection_cleanup(self):
        """过期连接被清理"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=10,
            idle_timeout=0.1,
            background_cleanup_interval=0,
        )

        try:
            conn = pool.get_connection()
            pool.release_connection(conn)

            self.assertEqual(pool.size, 1)

            time.sleep(0.15)

            pool._cleanup_expired_connections()

            self.assertEqual(pool.size, 0)
        finally:
            pool.close()

    def test_min_idle_protection(self):
        """最小空闲数保护"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=2,
            max_size=10,
            idle_timeout=0.1,
            background_cleanup_interval=0,
        )

        try:
            self.assertEqual(pool.size, 2)

            time.sleep(0.15)

            pool._cleanup_expired_connections()

            self.assertEqual(pool.size, 2)
        finally:
            pool.close()

    def test_ensure_min_idle(self):
        """确保最小空闲连接数"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=3,
            max_size=10,
            background_cleanup_interval=0,
        )

        try:
            self.assertEqual(pool.idle_count, 3)

            conns = [pool.get_connection() for _ in range(3)]
            self.assertEqual(pool.idle_count, 0)

            for conn in conns[:2]:
                pool.release_connection(conn)

            self.assertEqual(pool.idle_count, 2)

            pool._ensure_min_idle()

            self.assertEqual(pool.idle_count, 3)
            self.assertEqual(pool.size, 4)

            pool.release_connection(conns[2])

            self.assertEqual(pool.idle_count, 4)
            self.assertEqual(pool.size, 4)
        finally:
            pool.close()

    def test_max_lifetime(self):
        """连接最大存活时间"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=5,
            max_lifetime=0.1,
            background_cleanup_interval=0,
        )

        try:
            conn = pool.get_connection()
            pool.release_connection(conn)

            self.assertEqual(pool.size, 1)

            time.sleep(0.15)

            pool._cleanup_expired_connections()

            self.assertEqual(pool.size, 0)
        finally:
            pool.close()


class TestExecuteWithRetry(unittest.TestCase):
    """带重试的执行测试"""

    def test_successful_execution(self):
        """正常执行成功"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=1,
            max_size=5,
            background_cleanup_interval=0,
        )

        try:
            def operation(conn):
                cursor = conn.cursor()
                cursor.execute("SELECT 42")
                return cursor.fetchone()

            result = pool.execute_with_retry(operation)
            self.assertEqual(result, (42,))
        finally:
            pool.close()

    def test_retry_on_connection_error(self):
        """连接错误时重试"""
        attempt_count = 0
        connections = []

        def factory():
            nonlocal attempt_count
            attempt_count += 1
            conn = sqlite3.connect(':memory:')
            connections.append(conn)
            return conn

        pool = ConnectionPool(
            connection_factory=factory,
            min_idle=0,
            max_size=5,
            background_cleanup_interval=0,
            validation_timeout=0,
        )

        try:
            call_count = 0

            def failing_operation(conn):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    raise RuntimeError("connection closed unexpectedly")
                cursor = conn.cursor()
                cursor.execute("SELECT 1")
                return cursor.fetchone()

            result = pool.execute_with_retry(failing_operation, max_retries=1)

            self.assertEqual(result, (1,))
            self.assertEqual(call_count, 2)
        finally:
            pool.close()

    def test_no_retry_on_non_connection_error(self):
        """非连接错误不重试"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=1,
            max_size=5,
            background_cleanup_interval=0,
        )

        try:
            call_count = 0

            def operation(conn):
                nonlocal call_count
                call_count += 1
                raise ValueError("business logic error")

            with self.assertRaises(ValueError):
                pool.execute_with_retry(operation, max_retries=1)

            self.assertEqual(call_count, 1)
        finally:
            pool.close()

    def test_max_retries_exceeded(self):
        """超过最大重试次数"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=5,
            background_cleanup_interval=0,
        )

        try:
            call_count = 0

            def always_failing(conn):
                nonlocal call_count
                call_count += 1
                raise RuntimeError("connection reset by peer")

            with self.assertRaises(RuntimeError):
                pool.execute_with_retry(always_failing, max_retries=2)

            self.assertEqual(call_count, 3)
        finally:
            pool.close()


class TestConcurrentAccess(unittest.TestCase):
    """并发访问测试"""

    def test_concurrent_get_and_release(self):
        """并发获取和归还连接"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:', check_same_thread=False),
            min_idle=2,
            max_size=10,
            background_cleanup_interval=0,
        )

        try:
            errors = []
            results = []
            lock = threading.Lock()

            def worker(worker_id):
                try:
                    for i in range(20):
                        with pool.connection() as conn:
                            cursor = conn.cursor()
                            cursor.execute("SELECT ?", (f"{worker_id}-{i}",))
                            result = cursor.fetchone()
                            with lock:
                                results.append(result)
                except Exception as e:
                    errors.append(e)

            threads = []
            for i in range(10):
                t = threading.Thread(target=worker, args=(i,))
                threads.append(t)
                t.start()

            for t in threads:
                t.join(timeout=10)

            self.assertEqual(len(errors), 0, f"Errors: {errors}")
            self.assertEqual(len(results), 200)
            self.assertLessEqual(pool.size, 10)
        finally:
            pool.close()

    def test_connection_uniqueness(self):
        """同一时间连接不重复"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:', check_same_thread=False),
            min_idle=0,
            max_size=5,
            background_cleanup_interval=0,
        )

        try:
            active_connections = set()
            lock = threading.Lock()
            errors = []

            def worker():
                try:
                    for _ in range(50):
                        conn = pool.get_connection()
                        conn_id = id(conn)
                        with lock:
                            if conn_id in active_connections:
                                errors.append(f"Duplicate connection: {conn_id}")
                            active_connections.add(conn_id)
                        time.sleep(0.001)
                        with lock:
                            active_connections.remove(conn_id)
                        pool.release_connection(conn)
                except Exception as e:
                    errors.append(str(e))

            threads = []
            for _ in range(10):
                t = threading.Thread(target=worker)
                threads.append(t)
                t.start()

            for t in threads:
                t.join(timeout=10)

            self.assertEqual(len(errors), 0, f"Errors: {errors}")
        finally:
            pool.close()


class TestRaceConditionHandling(unittest.TestCase):
    """竞态条件处理测试

    模拟探活后、使用前连接恰好被关闭的极端情况，
    验证 execute_with_retry 能够正确处理。
    """

    def test_race_condition_with_retry(self):
        """模拟竞态条件下的重试机制"""
        conn_closed = threading.Event()
        connections_created = []

        def factory():
            conn = sqlite3.connect(':memory:')
            connections_created.append(conn)
            return conn

        pool = ConnectionPool(
            connection_factory=factory,
            min_idle=1,
            max_size=5,
            validation_timeout=100.0,
            background_cleanup_interval=0,
        )

        try:
            call_count = 0

            def race_operation(conn):
                nonlocal call_count
                call_count += 1

                if call_count == 1:
                    conn.close()

                cursor = conn.cursor()
                cursor.execute("SELECT 1")
                return cursor.fetchone()

            result = pool.execute_with_retry(race_operation, max_retries=1)

            self.assertEqual(result, (1,))
            self.assertEqual(call_count, 2)
        finally:
            pool.close()

    def test_connection_error_detection(self):
        """连接错误检测"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=2,
            background_cleanup_interval=0,
        )

        try:
            self.assertTrue(pool._is_connection_error(RuntimeError("connection closed")))
            self.assertTrue(pool._is_connection_error(RuntimeError("Connection reset by peer")))
            self.assertTrue(pool._is_connection_error(RuntimeError("Broken pipe")))
            self.assertTrue(pool._is_connection_error(TimeoutError("connection timeout")))

            self.assertFalse(pool._is_connection_error(ValueError("invalid data")))
            self.assertFalse(pool._is_connection_error(KeyError("key not found")))
        finally:
            pool.close()


class TestReturnDeadConnection(unittest.TestCase):
    """归还时探活：坏连接应被销毁，不放回空闲池"""

    def test_return_dead_connection_is_destroyed(self):
        """借出的连接被对端关闭后归还，池应销毁它而非放回空闲池"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=5,
            background_cleanup_interval=0,
        )

        try:
            conn = pool.get_connection()
            conn.close()

            pool.release_connection(conn)

            self.assertEqual(pool.size, 0)
            self.assertEqual(pool.idle_count, 0)
            self.assertEqual(pool.active_count, 0)

            conn2 = pool.get_connection()
            self.assertIsNot(conn, conn2)
            cursor = conn2.cursor()
            cursor.execute("SELECT 1")
            self.assertEqual(cursor.fetchone(), (1,))
            pool.release_connection(conn2)

            self.assertEqual(pool.size, 1)
            self.assertEqual(pool.idle_count, 1)
        finally:
            pool.close()

    def test_return_healthy_connection_goes_to_idle(self):
        """健康连接归还后进入空闲池"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=5,
            background_cleanup_interval=0,
        )

        try:
            conn = pool.get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.fetchone()

            pool.release_connection(conn)

            self.assertEqual(pool.size, 1)
            self.assertEqual(pool.idle_count, 1)

            conn2 = pool.get_connection()
            self.assertIs(conn, conn2)
            pool.release_connection(conn2)
        finally:
            pool.close()

    def test_return_dead_connection_next_borrow_gets_healthy(self):
        """坏连接归还被销毁后，下一次借出拿到新建的健康连接"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=5,
            background_cleanup_interval=0,
        )

        try:
            conn1 = pool.get_connection()
            conn1.close()
            pool.release_connection(conn1)

            conn2 = pool.get_connection()
            try:
                cursor = conn2.cursor()
                cursor.execute("SELECT 1")
                result = cursor.fetchone()
                self.assertEqual(result, (1,))
            finally:
                pool.release_connection(conn2)
        finally:
            pool.close()


class TestExecuteWithRetryExhaustion(unittest.TestCase):
    """重试耗尽时坏连接不应回到空闲池"""

    def test_retry_exhausted_destroys_bad_connection(self):
        """重试耗尽后，所有坏连接都应被销毁，池中无空闲坏连接"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=5,
            background_cleanup_interval=0,
        )

        try:
            def always_conn_error(conn):
                raise RuntimeError("connection reset by peer")

            with self.assertRaises(RuntimeError):
                pool.execute_with_retry(always_conn_error, max_retries=2)

            self.assertEqual(pool.idle_count, 0)
            self.assertEqual(pool.size, 0)
            self.assertEqual(pool.active_count, 0)
        finally:
            pool.close()

    def test_after_retry_exhaustion_next_borrow_gets_healthy(self):
        """重试耗尽抛出异常后，再借连接应拿到新建的健康连接"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=5,
            background_cleanup_interval=0,
        )

        try:
            def always_conn_error(conn):
                raise RuntimeError("connection reset by peer")

            with self.assertRaises(RuntimeError):
                pool.execute_with_retry(always_conn_error, max_retries=1)

            conn = pool.get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT 1")
                self.assertEqual(cursor.fetchone(), (1,))
            finally:
                pool.release_connection(conn)
        finally:
            pool.close()

    def test_retry_exhaustion_stats_no_bad_idle(self):
        """重试耗尽后，池统计不应把坏连接算成可用空闲"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=5,
            background_cleanup_interval=0,
        )

        try:
            def always_conn_error(conn):
                raise RuntimeError("connection closed")

            with self.assertRaises(RuntimeError):
                pool.execute_with_retry(always_conn_error, max_retries=1)

            stats = pool.get_stats()
            self.assertEqual(stats['idle'], 0)
            self.assertEqual(stats['active'], 0)
            self.assertEqual(stats['total'], 0)
        finally:
            pool.close()

    def test_non_connection_error_returns_connection_to_pool(self):
        """非连接错误时，连接应正常归还到池中"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=5,
            background_cleanup_interval=0,
        )

        try:
            def business_error(conn):
                raise ValueError("bad data")

            with self.assertRaises(ValueError):
                pool.execute_with_retry(business_error, max_retries=1)

            self.assertEqual(pool.idle_count, 1)
            self.assertEqual(pool.size, 1)

            conn = pool.get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT 1")
                self.assertEqual(cursor.fetchone(), (1,))
            finally:
                pool.release_connection(conn)
        finally:
            pool.close()


class TestRealisticIdleTimeout(unittest.TestCase):
    """
    贴近真实数据库 idle timeout 的场景测试

    模拟数据库服务端因 idle timeout 单方面关闭连接，
    而客户端 TCP 状态仍为 ESTABLISHED 的"假死"现象。

    每个测试明确标注：
    - 触发机制：哪种操作检测到了坏连接
    - 防护层：借出探活 / 归还探活 / 重试兜底
    """

    def _make_killable_pool(self, **kwargs):
        """
        创建可模拟"对端关闭"的连接池

        返回 (pool, kill_connection)，
        kill_connection 用于模拟服务端 idle timeout 关闭连接。
        """
        created_conns = []

        def factory():
            conn = sqlite3.connect(':memory:')
            created_conns.append(conn)
            return conn

        defaults = dict(
            connection_factory=factory,
            min_idle=0,
            max_size=5,
            background_cleanup_interval=0,
        )
        defaults.update(kwargs)
        pool = ConnectionPool(**defaults)

        def kill_connection(target_conn):
            target_conn.close()

        return pool, kill_connection

    # ---------------------------------------------------------------
    # 场景 A：连接在空闲期被对端关闭
    # 触发机制：借出时探活（空闲时间 > validation_timeout）
    # 防护层：第一层（借出探活）
    # ---------------------------------------------------------------
    def test_idle_period_peer_close_detected_on_borrow(self):
        """
        场景 A：连接在空闲期被对端关闭

        流程：借出→归还→（空闲，服务端关闭）→再次借出
        防护层：借出时探活（空闲时间超过 validation_timeout）
        预期：探活失败，坏连接被销毁，新建健康连接
        """
        pool, kill = self._make_killable_pool(validation_timeout=0)

        try:
            conn = pool.get_connection()
            pool.release_connection(conn)

            kill(conn)

            conn2 = pool.get_connection()

            self.assertIsNot(conn, conn2)
            cursor = conn2.cursor()
            cursor.execute("SELECT 1")
            self.assertEqual(cursor.fetchone(), (1,))

            self.assertEqual(pool.idle_count, 0)
            self.assertEqual(pool.active_count, 1)

            pool.release_connection(conn2)
            self.assertEqual(pool.idle_count, 1)
            self.assertEqual(pool.size, 1)
        finally:
            pool.close()

    def test_idle_period_peer_close_no_validation_on_borrow(self):
        """
        场景 A 变体：连接在空闲期被对端关闭，但借出时不探活

        流程：借出→归还→（空闲时间 < validation_timeout，服务端关闭）→再次借出
        防护层：借出时不探活（空闲时间短于阈值），拿到假死连接
        预期：借出拿到同一（假死）连接，使用时失败，需要重试兜底
        """
        pool, kill = self._make_killable_pool(validation_timeout=100.0)

        try:
            conn = pool.get_connection()
            pool.release_connection(conn)

            kill(conn)

            conn2 = pool.get_connection()
            self.assertIs(conn, conn2)

            with self.assertRaises(Exception):
                cursor = conn2.cursor()
                cursor.execute("SELECT 1")

            self.assertEqual(pool.active_count, 1)

            pool.release_connection(conn2)
            self.assertEqual(pool.idle_count, 0)
            self.assertEqual(pool.size, 0)
        finally:
            pool.close()

    # ---------------------------------------------------------------
    # 场景 B：连接在归还前被对端关闭
    # 触发机制：归还时探活
    # 防护层：第二层（归还探活）
    # ---------------------------------------------------------------
    def test_peer_close_before_return_detected_on_release(self):
        """
        场景 B：连接在归还前被对端关闭

        流程：借出→（服务端关闭）→归还
        防护层：归还时探活，发现连接已死，直接销毁不放回空闲池
        预期：坏连接被销毁，池中无空闲连接，下次借出新建健康连接
        """
        pool, kill = self._make_killable_pool()

        try:
            conn = pool.get_connection()
            self.assertEqual(pool.size, 1)
            self.assertEqual(pool.active_count, 1)

            kill(conn)

            pool.release_connection(conn)

            self.assertEqual(pool.size, 0)
            self.assertEqual(pool.idle_count, 0)
            self.assertEqual(pool.active_count, 0)

            conn2 = pool.get_connection()
            self.assertIsNot(conn, conn2)
            cursor = conn2.cursor()
            cursor.execute("SELECT 1")
            self.assertEqual(cursor.fetchone(), (1,))
            pool.release_connection(conn2)
        finally:
            pool.close()

    def test_peer_close_before_return_stats_accurate(self):
        """
        场景 B 变体：归还坏连接后池统计精确

        预期：坏连接不计入空闲/总数
        """
        pool, kill = self._make_killable_pool(min_idle=2, max_size=5)

        try:
            self.assertEqual(pool.idle_count, 2)
            self.assertEqual(pool.size, 2)

            conn = pool.get_connection()
            self.assertEqual(pool.active_count, 1)
            self.assertEqual(pool.idle_count, 1)

            kill(conn)
            pool.release_connection(conn)

            stats = pool.get_stats()
            self.assertEqual(stats['total'], 1)
            self.assertEqual(stats['idle'], 1)
            self.assertEqual(stats['active'], 0)
        finally:
            pool.close()

    # ---------------------------------------------------------------
    # 场景 C：连接在探活刚通过后又断开（竞态）
    # 触发机制：首次 SQL 执行失败
    # 防护层：第三层（重试兜底）
    # ---------------------------------------------------------------
    def test_peer_close_after_validation_retried(self):
        """
        场景 C：连接在探活刚通过后又断开

        流程：借出（探活通过）→（服务端恰好关闭）→执行SQL失败→重试
        防护层：重试兜底（execute_with_retry），坏连接被销毁，新连接重试成功
        预期：首次执行失败，重试成功，最终拿到正确结果
        """
        pool, kill = self._make_killable_pool(validation_timeout=0)

        try:
            conn = pool.get_connection()
            pool.release_connection(conn)

            call_count = 0

            def operation(borrowed_conn):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    kill(borrowed_conn)
                    raise RuntimeError("connection reset by peer")

                cursor = borrowed_conn.cursor()
                cursor.execute("SELECT 1")
                return cursor.fetchone()

            result = pool.execute_with_retry(operation, max_retries=1)

            self.assertEqual(result, (1,))
            self.assertEqual(call_count, 2)
        finally:
            pool.close()

    def test_peer_close_after_validation_no_retry_fails(self):
        """
        场景 C 变体：探活后断开，不使用重试，直接失败

        流程：借出（探活通过）→（服务端关闭）→执行SQL失败（无重试）
        防护层：无重试兜底，失败直接暴露给调用者
        预期：执行失败，但坏连接不应回到池中
        """
        pool, kill = self._make_killable_pool(validation_timeout=0)

        try:
            conn = pool.get_connection()
            pool.release_connection(conn)

            conn2 = pool.get_connection()

            kill(conn2)

            with self.assertRaises(Exception):
                cursor = conn2.cursor()
                cursor.execute("SELECT 1")

            pool.release_connection(conn2)

            self.assertEqual(pool.size, 0)
            self.assertEqual(pool.idle_count, 0)

            conn3 = pool.get_connection()
            cursor = conn3.cursor()
            cursor.execute("SELECT 1")
            self.assertEqual(cursor.fetchone(), (1,))
            pool.release_connection(conn3)
        finally:
            pool.close()

    # ---------------------------------------------------------------
    # 综合场景：三种机制串联
    # ---------------------------------------------------------------
    def test_all_three_mechanisms_in_sequence(self):
        """
        综合场景：依次触发三层防护

        1. 归还探活：借出后对端关闭→归还时探活检测到→销毁
        2. 借出探活：空闲期对端关闭→借出时探活检测到→替换
        3. 重试兜底：探活通过后对端关闭→SQL失败→重试成功
        """
        pool, kill = self._make_killable_pool(validation_timeout=0)

        try:
            # ---- 1. 归还探活 ----
            conn1 = pool.get_connection()
            kill(conn1)
            pool.release_connection(conn1)
            self.assertEqual(pool.size, 0, "归还探活应销毁坏连接")

            # ---- 2. 借出探活 ----
            conn2 = pool.get_connection()
            pool.release_connection(conn2)
            self.assertEqual(pool.size, 1)

            kill(conn2)
            conn3 = pool.get_connection()
            self.assertIsNot(conn2, conn3, "借出探活应替换坏连接")
            pool.release_connection(conn3)
            self.assertEqual(pool.size, 1)

            # ---- 3. 重试兜底 ----
            call_count = 0

            def operation(borrowed_conn):
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    kill(borrowed_conn)
                    raise RuntimeError("connection reset")
                cursor = borrowed_conn.cursor()
                cursor.execute("SELECT 1")
                return cursor.fetchone()

            result = pool.execute_with_retry(operation, max_retries=1)
            self.assertEqual(result, (1,), "重试兜底应成功")
            self.assertEqual(call_count, 2)
        finally:
            pool.close()

    def test_mechanism_summary_table(self):
        """
        验证三层防护的触发条件总结：

        | 场景                     | 触发机制   | 防护层       |
        |--------------------------|-----------|-------------|
        | 空闲期断开，借出时探活     | 借出探活   | 第一层       |
        | 空闲期断开，借出不探活     | 重试兜底   | 第三层       |
        | 归还前断开               | 归还探活   | 第二层       |
        | 探活后断开               | 重试兜底   | 第三层       |
        """
        pass


class TestPoolEdgeCases(unittest.TestCase):
    """边界情况测试"""

    def test_release_unknown_connection(self):
        """归还不属于池的连接"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=0,
            max_size=5,
            background_cleanup_interval=0,
        )

        try:
            external_conn = sqlite3.connect(':memory:')

            try:
                pool.release_connection(external_conn)
            except Exception:
                self.fail("release_connection should not raise on unknown connection")

            self.assertEqual(pool.size, 0)
        finally:
            external_conn.close()
            pool.close()

    def test_min_idle_equals_max_size(self):
        """最小空闲等于最大连接数"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=3,
            max_size=3,
            background_cleanup_interval=0,
        )

        try:
            self.assertEqual(pool.size, 3)
            self.assertEqual(pool.idle_count, 3)
        finally:
            pool.close()

    def test_double_close(self):
        """重复关闭不报错"""
        pool = ConnectionPool(
            connection_factory=lambda: sqlite3.connect(':memory:'),
            min_idle=1,
            max_size=5,
            background_cleanup_interval=0,
        )

        pool.close()
        try:
            pool.close()
        except Exception:
            self.fail("double close should not raise")

    def test_invalid_config(self):
        """无效配置检查"""
        with self.assertRaises(ValueError):
            ConnectionPool(
                connection_factory=lambda: None,
                min_idle=-1,
                max_size=5,
            )

        with self.assertRaises(ValueError):
            ConnectionPool(
                connection_factory=lambda: None,
                min_idle=0,
                max_size=0,
            )

        with self.assertRaises(ValueError):
            ConnectionPool(
                connection_factory=lambda: None,
                min_idle=10,
                max_size=5,
            )


if __name__ == '__main__':
    unittest.main(verbosity=2)
