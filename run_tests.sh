#!/bin/bash

# AdaptiveGB HPC Test Runner
# This script runs the test suite with various options

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}🧪 AdaptiveGB HPC Test Suite${NC}"
echo "=================================="

# Check if virtual environment is activated
if [[ "$VIRTUAL_ENV" == "" ]]; then
    echo -e "${YELLOW}⚠️  Virtual environment not detected. Activating...${NC}"
    source venv/bin/activate
fi

# Function to run tests
run_tests() {
    local test_type="$1"
    local extra_args="$2"
    
    echo -e "\n${BLUE}Running $test_type tests...${NC}"
    echo "Command: pytest $extra_args"
    
    if pytest $extra_args; then
        echo -e "\n${GREEN}✅ $test_type tests passed!${NC}"
        return 0
    else
        echo -e "\n${RED}❌ $test_type tests failed!${NC}"
        return 1
    fi
}

# Parse command line arguments
case "${1:-all}" in
    "unit")
        run_tests "Unit" "tests/unit/ -v"
        ;;
    "integration")
        run_tests "Integration" "tests/integration/ -v"
        ;;
    "performance")
        run_tests "Performance" "tests/performance/ -v"
        ;;
    "fast")
        run_tests "Fast" "tests/ -v -m 'not slow'"
        ;;
    "coverage")
        echo -e "\n${BLUE}Running tests with coverage...${NC}"
        pytest --cov=src --cov-report=html --cov-report=term-missing --cov-fail-under=80
        echo -e "\n${GREEN}📊 Coverage report generated in htmlcov/${NC}"
        ;;
    "quick")
        echo -e "\n${BLUE}Running quick test...${NC}"
        pytest tests/unit/test_adaptive_gb.py::TestAdaptiveGBModelInitialization::test_default_initialization -v
        ;;
    "all")
        echo -e "\n${BLUE}Running all tests...${NC}"
        pytest tests/ -v
        ;;
    "help"|"-h"|"--help")
        echo "Usage: $0 [test_type]"
        echo ""
        echo "Test types:"
        echo "  unit         - Run unit tests only"
        echo "  integration  - Run integration tests only"
        echo "  performance  - Run performance tests only"
        echo "  fast         - Run tests excluding slow ones"
        echo "  coverage     - Run tests with coverage report"
        echo "  quick        - Run a single quick test"
        echo "  all          - Run all tests (default)"
        echo "  help         - Show this help message"
        echo ""
        echo "Examples:"
        echo "  $0 unit"
        echo "  $0 coverage"
        echo "  $0 fast"
        ;;
    *)
        echo -e "${RED}❌ Unknown test type: $1${NC}"
        echo "Use '$0 help' for usage information"
        exit 1
        ;;
esac

# Final status
if [ $? -eq 0 ]; then
    echo -e "\n${GREEN}🎉 All requested tests completed successfully!${NC}"
else
    echo -e "\n${RED}💥 Some tests failed. Check the output above for details.${NC}"
    exit 1
fi
