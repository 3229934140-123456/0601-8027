"""
连接池使用示例

演示如何使用 ConnectionPool 进行数据库操作，
以及各种场景下的最佳实践。
"""

import sqlite3
import logging
import time
import threading

from connection_pool import ConnectionPool

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)


def create_sqlite_connection():
    """SQLite 连接工厂函数"""
    conn = sqlite3.connect(':memory:', check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def example_basic_usage():
    """基本用法：获取连接、执行查询、归还连接"""
    print("\n=== 基本用法示例 ===")

    pool = ConnectionPool(
        connection_factory=create_sqlite_connection,
        min_idle=1,
        max_size=5,
        validation_timeout=10.0,
        idle_timeout=60.0,
    )

    try:
        conn = pool.get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            result = cursor.fetchone()
            print(f"查询结果: {result}")
        finally:
            pool.release_connection(conn)

        print(f"连接池状态: {pool.get_stats()}")

    finally:
        pool.close()


def example_context_manager():
    """使用上下文管理器（推荐）"""
    print("\n=== 上下文管理器示例 ===")

    pool = ConnectionPool(
        connection_factory=create_sqlite_connection,
        min_idle=2,
        max_size=5,
    )

    try:
        with pool.connection() as conn:
            cursor = conn.cursor()
            cursor.execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, name TEXT)")
            cursor.execute("INSERT INTO users (name) VALUES (?)", ("Alice",))
            conn.commit()

        with pool.connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users")
            rows = cursor.fetchall()
            print(f"用户列表: {rows}")

        print(f"连接池状态: {pool.get_stats()}")

    finally:
        pool.close()


def example_execute_with_retry():
    """使用 execute_with_retry 处理竞态条件"""
    print("\n=== 带重试的执行示例 ===")

    pool = ConnectionPool(
        connection_factory=create_sqlite_connection,
        min_idle=1,
        max_size=5,
    )

    try:
        def query_users(conn):
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            return cursor.fetchone()

        result = pool.execute_with_retry(query_users, max_retries=1)
        print(f"查询结果: {result}")

        print(f"连接池状态: {pool.get_stats()}")

    finally:
        pool.close()


def example_concurrent_access():
    """多线程并发访问示例"""
    print("\n=== 多线程并发示例 ===")

    pool = ConnectionPool(
        connection_factory=create_sqlite_connection,
        min_idle=2,
        max_size=5,
        validation_timeout=5.0,
    )

    try:
        def worker(worker_id):
            for i in range(3):
                with pool.connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute("SELECT ?", (f"worker-{worker_id}-{i}",))
                    result = cursor.fetchone()
                    time.sleep(0.05)
            print(f"Worker {worker_id} 完成")

        threads = []
        for i in range(5):
            t = threading.Thread(target=worker, args=(i,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        print(f"连接池状态: {pool.get_stats()}")

    finally:
        pool.close()


def example_pool_stats():
    """连接池监控统计"""
    print("\n=== 连接池统计示例 ===")

    pool = ConnectionPool(
        connection_factory=create_sqlite_connection,
        min_idle=2,
        max_size=10,
    )

    try:
        stats = pool.get_stats()
        print(f"初始状态: {stats}")

        conns = [pool.get_connection() for _ in range(5)]
        stats = pool.get_stats()
        print(f"借出5个后: {stats}")
        print(f"  - 总连接数: {pool.size}")
        print(f"  - 空闲数: {pool.idle_count}")
        print(f"  - 活跃数: {pool.active_count}")

        for conn in conns[:3]:
            pool.release_connection(conn)
        stats = pool.get_stats()
        print(f"归还3个后: {stats}")

        for conn in conns[3:]:
            pool.release_connection(conn)
        stats = pool.get_stats()
        print(f"全部归还后: {stats}")

    finally:
        pool.close()


def example_idle_connection_cleanup():
    """空闲连接清理演示"""
    print("\n=== 空闲连接清理示例 ===")

    pool = ConnectionPool(
        connection_factory=create_sqlite_connection,
        min_idle=1,
        max_size=10,
        idle_timeout=1.0,
        background_cleanup_interval=0.5,
        validation_timeout=0.5,
    )

    try:
        print(f"初始状态: {pool.get_stats()}")

        conns = [pool.get_connection() for _ in range(5)]
        for conn in conns:
            pool.release_connection(conn)

        print(f"借出并归还后: {pool.get_stats()}")

        print("等待空闲超时...")
        time.sleep(2.0)

        stats = pool.get_stats()
        print(f"空闲超时后: {stats}")
        print(f"（保留了 min_idle={pool._min_idle} 个连接）")

    finally:
        pool.close()


if __name__ == '__main__':
    example_basic_usage()
    example_context_manager()
    example_execute_with_retry()
    example_concurrent_access()
    example_pool_stats()
    example_idle_connection_cleanup()
    print("\n=== 所有示例运行完成 ===")
