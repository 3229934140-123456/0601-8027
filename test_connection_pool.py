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
