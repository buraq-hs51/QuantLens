#!/usr/bin/env python3
"""Comprehensive API test suite."""

import sys
import json
import time
import subprocess
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

try:
    import requests
except ImportError:
    print("Installing requests...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "requests", "-q"])
    import requests


@dataclass
class TestResult:
    name: str
    passed: bool
    status_code: int
    response_time_ms: float
    message: str = ""
    data: Optional[dict] = None


class APITester:
    """API endpoint tester."""
    
    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        self.base_url = base_url
        self.results: list[TestResult] = []
        self.session = requests.Session()
    
    def test(self, name: str, method: str, path: str, 
             expected_status: int = 200, json_data: dict = None,
             check_fields: list = None) -> TestResult:
        """Run a single test."""
        url = f"{self.base_url}{path}"
        
        try:
            start = time.time()
            if method == "GET":
                resp = self.session.get(url, timeout=10)
            elif method == "POST":
                resp = self.session.post(url, json=json_data, timeout=10)
            else:
                raise ValueError(f"Unknown method: {method}")
            
            elapsed = (time.time() - start) * 1000
            
            passed = resp.status_code == expected_status
            message = ""
            data = None
            
            if passed and resp.status_code == 200:
                try:
                    data = resp.json()
                    # Check required fields
                    if check_fields:
                        if isinstance(data, list):
                            if len(data) > 0:
                                for field in check_fields:
                                    if field not in data[0]:
                                        passed = False
                                        message = f"Missing field: {field}"
                                        break
                        elif isinstance(data, dict):
                            for field in check_fields:
                                if field not in data:
                                    passed = False
                                    message = f"Missing field: {field}"
                                    break
                except json.JSONDecodeError:
                    passed = False
                    message = "Invalid JSON response"
            elif not passed:
                message = f"Expected {expected_status}, got {resp.status_code}"
                try:
                    data = resp.json()
                except:
                    pass
            
            result = TestResult(
                name=name,
                passed=passed,
                status_code=resp.status_code,
                response_time_ms=round(elapsed, 2),
                message=message,
                data=data,
            )
            
        except requests.exceptions.ConnectionError:
            result = TestResult(
                name=name,
                passed=False,
                status_code=0,
                response_time_ms=0,
                message="Connection refused - is server running?",
            )
        except Exception as e:
            result = TestResult(
                name=name,
                passed=False,
                status_code=0,
                response_time_ms=0,
                message=str(e),
            )
        
        self.results.append(result)
        return result
    
    def print_result(self, r: TestResult):
        """Print single test result."""
        status = "✅" if r.passed else "❌"
        print(f"  {status} {r.name}")
        print(f"     Status: {r.status_code} | Time: {r.response_time_ms}ms")
        if r.message:
            print(f"     Message: {r.message}")
        if r.data and not r.passed:
            print(f"     Response: {json.dumps(r.data, indent=2)[:200]}")
    
    def print_summary(self):
        """Print test summary."""
        passed = sum(1 for r in self.results if r.passed)
        total = len(self.results)
        
        print("\n" + "=" * 60)
        print(f"Test Summary: {passed}/{total} passed")
        print("=" * 60)
        
        if passed == total:
            print("✅ All tests passed!")
        else:
            print("❌ Some tests failed:")
            for r in self.results:
                if not r.passed:
                    print(f"   - {r.name}: {r.message}")
        
        # Performance summary
        times = [r.response_time_ms for r in self.results if r.response_time_ms > 0]
        if times:
            print(f"\nPerformance:")
            print(f"  Avg response time: {sum(times)/len(times):.2f}ms")
            print(f"  Max response time: {max(times):.2f}ms")
            print(f"  Min response time: {min(times):.2f}ms")


def main():
    print("\n" + "=" * 60)
    print("NL2SQL API Test Suite")
    print("=" * 60 + "\n")
    
    tester = APITester()
    
    # -------------------------------------------------------------------------
    # General Endpoints
    # -------------------------------------------------------------------------
    print("1. General Endpoints")
    print("-" * 40)
    
    r = tester.test(
        "Root endpoint",
        "GET", "/",
        check_fields=["name", "status"]
    )
    tester.print_result(r)
    
    r = tester.test(
        "Health check",
        "GET", "/health",
        check_fields=["status", "database", "uptime_seconds"]
    )
    tester.print_result(r)
    
    # -------------------------------------------------------------------------
    # Indices Endpoints
    # -------------------------------------------------------------------------
    print("\n2. Indices Endpoints")
    print("-" * 40)
    
    r = tester.test(
        "Get all indices",
        "GET", "/api/v1/indices",
        check_fields=["symbol", "date", "close"]
    )
    tester.print_result(r)
    if r.data:
        print(f"     Found {len(r.data)} indices")
    
    r = tester.test(
        "Get STI index",
        "GET", "/api/v1/indices/STI",
        check_fields=["symbol", "date", "close"]
    )
    tester.print_result(r)
    if r.data:
        print(f"     STI: {r.data.get('close')} on {r.data.get('date')}")
    
    r = tester.test(
        "Get SPX index",
        "GET", "/api/v1/indices/SPX",
        check_fields=["symbol", "close"]
    )
    tester.print_result(r)
    
    r = tester.test(
        "Get index history",
        "GET", "/api/v1/indices/STI/history?days=10",
        check_fields=["symbol", "data_points", "data"]
    )
    tester.print_result(r)
    if r.data:
        print(f"     Got {r.data.get('data_points')} data points")
    
    r = tester.test(
        "Get invalid index (404)",
        "GET", "/api/v1/indices/INVALID",
        expected_status=404
    )
    tester.print_result(r)
    
    # -------------------------------------------------------------------------
    # Stocks Endpoints
    # -------------------------------------------------------------------------
    print("\n3. Stocks Endpoints")
    print("-" * 40)
    
    r = tester.test(
        "Get all stocks",
        "GET", "/api/v1/stocks",
        check_fields=["symbol"]
    )
    tester.print_result(r)
    if r.data:
        print(f"     Found {len(r.data)} stocks")
    
    r = tester.test(
        "Get DBS stock",
        "GET", "/api/v1/stocks/D05.SI",
        check_fields=["symbol", "name"]
    )
    tester.print_result(r)
    if r.data:
        print(f"     {r.data.get('name')}: ${r.data.get('latest_price')}")
    
    r = tester.test(
        "Get stock history",
        "GET", "/api/v1/stocks/D05.SI/history?days=10",
        check_fields=["symbol", "data"]
    )
    tester.print_result(r)
    
    # -------------------------------------------------------------------------
    # Technical Indicators
    # -------------------------------------------------------------------------
    print("\n4. Technical Indicators")
    print("-" * 40)
    
    r = tester.test(
        "Get STI indicators",
        "GET", "/api/v1/indicators/STI",
        check_fields=["symbol", "date"]
    )
    tester.print_result(r)
    if r.data:
        print(f"     RSI: {r.data.get('rsi_14')}, MACD: {r.data.get('macd')}")
    
    r = tester.test(
        "Get indicator history",
        "GET", "/api/v1/indicators/STI/history?days=5"
    )
    tester.print_result(r)
    
    # -------------------------------------------------------------------------
    # Market Overview
    # -------------------------------------------------------------------------
    print("\n5. Market Overview")
    print("-" * 40)
    
    r = tester.test(
        "Singapore market",
        "GET", "/api/v1/market/singapore",
        check_fields=["region", "sti", "stocks"]
    )
    tester.print_result(r)
    if r.data:
        sti = r.data.get('sti', {})
        print(f"     STI: {sti.get('close') if sti else 'N/A'}")
        print(f"     Stocks: {len(r.data.get('stocks', []))}")
    
    r = tester.test(
        "US market",
        "GET", "/api/v1/market/us",
        check_fields=["region", "indices"]
    )
    tester.print_result(r)
    if r.data:
        print(f"     Indices: {len(r.data.get('indices', []))}")
    
    # -------------------------------------------------------------------------
    # NL2SQL Query
    # -------------------------------------------------------------------------
    print("\n6. NL2SQL Query Engine")
    print("-" * 40)
    
    r = tester.test(
        "Query examples",
        "GET", "/api/v1/query/examples",
        check_fields=["examples"]
    )
    tester.print_result(r)
    
    # Test various NL queries
    queries = [
        ("STI query", "What is the current STI price?"),
        ("S&P query", "Show me the last 5 days of S&P 500"),
        ("Technical query", "Get RSI indicators"),
        ("Volume query", "Show top 5 stocks by volume"),
        ("General query", "Show all market indices"),
    ]
    
    for name, question in queries:
        r = tester.test(
            f"NL2SQL: {name}",
            "POST", "/api/v1/query",
            json_data={"question": question},
            check_fields=["question", "sql", "results", "row_count"]
        )
        tester.print_result(r)
        if r.data:
            print(f"     Intent: {r.data.get('intent')}")
            print(f"     Rows: {r.data.get('row_count')}")
            print(f"     Time: {r.data.get('execution_time_ms')}ms")
    
    # Test validation
    r = tester.test(
        "NL2SQL: Empty query (validation)",
        "POST", "/api/v1/query",
        json_data={"question": ""},
        expected_status=422  # Validation error
    )
    tester.print_result(r)
    
    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    tester.print_summary()
    
    return 0 if all(r.passed for r in tester.results) else 1


if __name__ == "__main__":
    sys.exit(main())
