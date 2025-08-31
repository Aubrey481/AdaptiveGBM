"""
Main test runner for AdaptiveGB HPC project.
This file can be run directly to execute all tests.
"""
import pytest
import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def main():
    """Run all tests."""
    print("🚀 Starting AdaptiveGB HPC Test Suite")
    print("=" * 50)
    
    # Run tests with coverage
    args = [
        "--verbose",
        "--tb=short",
        "--durations=10",
        "--cov=src",
        "--cov-report=html",
        "--cov-report=term-missing",
        "--cov-fail-under=80"
    ]
    
    # Run the tests
    exit_code = pytest.main(args)
    
    if exit_code == 0:
        print("\n✅ All tests passed!")
        print("📊 Coverage report generated in htmlcov/")
    else:
        print(f"\n❌ Tests failed with exit code: {exit_code}")
    
    return exit_code

if __name__ == "__main__":
    sys.exit(main())
