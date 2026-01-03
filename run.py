#!/usr/bin/env python3
"""Production startup script with proper checks and initialization."""

import os
import sys
import time
import signal
import subprocess
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


def check_environment():
    """Verify environment is properly configured."""
    print("Checking environment...")
    
    # Check Python version
    if sys.version_info < (3, 10):
        print(f"❌ Python 3.10+ required, got {sys.version}")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}")
    
    # Check virtual environment
    if not hasattr(sys, 'real_prefix') and not (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("⚠️  Not running in virtual environment (recommended)")
    else:
        print("✅ Virtual environment active")
    
    # Check required packages
    required = ['fastapi', 'uvicorn', 'duckdb', 'pydantic', 'python-dotenv']
    missing = []
    
    for pkg in required:
        try:
            __import__(pkg.replace('-', '_'))
        except ImportError:
            missing.append(pkg)
    
    if missing:
        print(f"❌ Missing packages: {', '.join(missing)}")
        print("   Run: pip install " + " ".join(missing))
        return False
    print(f"✅ All required packages installed")
    
    return True


def check_database():
    """Verify database exists and has data."""
    print("\nChecking database...")
    
    db_path = PROJECT_ROOT / "data" / "warehouse.duckdb"
    
    if not db_path.exists():
        print(f"❌ Database not found: {db_path}")
        print("   Run: python scripts/quick_init.py && python scripts/quick_seed.py")
        return False
    
    print(f"✅ Database found: {db_path}")
    
    # Check tables
    import duckdb
    conn = duckdb.connect(str(db_path), read_only=True)
    
    tables = conn.execute("SHOW TABLES").fetchall()
    table_names = [t[0] for t in tables]
    
    required_tables = ['indices', 'market_data_daily', 'securities_master', 'technical_indicators']
    missing_tables = [t for t in required_tables if t not in table_names]
    
    if missing_tables:
        print(f"❌ Missing tables: {', '.join(missing_tables)}")
        conn.close()
        return False
    
    print(f"✅ Tables: {', '.join(table_names)}")
    
    # Check data
    for table in required_tables[:2]:  # Check first two tables
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if count == 0:
            print(f"⚠️  Table '{table}' is empty")
        else:
            print(f"   {table}: {count} rows")
    
    conn.close()
    return True


def check_env_file():
    """Check .env file exists."""
    print("\nChecking configuration...")
    
    env_file = PROJECT_ROOT / ".env"
    env_example = PROJECT_ROOT / ".env.example"
    
    if not env_file.exists():
        if env_example.exists():
            print("⚠️  .env file missing, using defaults")
        else:
            print("⚠️  No .env file found, using defaults")
    else:
        print("✅ .env file found")
    
    return True


def start_server(host="0.0.0.0", port=8000, reload=False):
    """Start the API server."""
    print("\n" + "=" * 60)
    print("Starting NL2SQL Quant Finance API Server")
    print("=" * 60)
    
    server_file = PROJECT_ROOT / "server.py"
    
    if not server_file.exists():
        print(f"❌ Server file not found: {server_file}")
        return False
    
    print(f"\n🚀 Starting server on http://{host}:{port}")
    print("   API Docs: http://127.0.0.1:{}/docs".format(port))
    print("   Health:   http://127.0.0.1:{}/health".format(port))
    print("\nPress Ctrl+C to stop\n")
    print("=" * 60 + "\n")
    
    # Run uvicorn
    cmd = [
        sys.executable, "-m", "uvicorn",
        "server:app",
        "--host", host,
        "--port", str(port),
    ]
    
    if reload:
        cmd.append("--reload")
    
    try:
        os.chdir(PROJECT_ROOT)
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n\nServer stopped")
    
    return True


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="NL2SQL API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument("--skip-checks", action="store_true", help="Skip pre-flight checks")
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("NL2SQL Quant Finance Platform - Pre-flight Checks")
    print("=" * 60 + "\n")
    
    if not args.skip_checks:
        if not check_environment():
            sys.exit(1)
        
        if not check_database():
            sys.exit(1)
        
        check_env_file()
        
        print("\n✅ All checks passed!")
    
    start_server(args.host, args.port, args.reload)


if __name__ == "__main__":
    main()
