CXX = g++
CXXFLAGS = -O3 -Wall -Wextra -std=c++17 -fopenmp -Iinclude
LDFLAGS = -fopenmp -lpthread -lrt

SRC_COMMON = src/ran_reentrant.cpp src/montecarlo_pi.cpp
OBJ_COMMON = $(SRC_COMMON:src/%.cpp=build/%.o)

TARGET = bin/montecarlo_solver
TEST_TARGET = bin/run_tests

.PHONY: all clean test compare benchmark

all: $(TARGET) $(TEST_TARGET)

build/%.o: src/%.cpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build:
	mkdir -p build bin

$(TARGET): $(OBJ_COMMON) build/main.o | build
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build/main.o: src/main.cpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TEST_TARGET): $(OBJ_COMMON) build/test_montecarlo.o | build
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build/test_montecarlo.o: tests/test_montecarlo.cpp | build
	$(CXX) $(CXXFLAGS) -UNDEBUG -c $< -o $@

test: $(TEST_TARGET)
	@./$(TEST_TARGET)

compare: $(TARGET)
	@./$(TARGET) --compare-rng --samples 100000000

benchmark: $(TARGET)
	@./$(TARGET) --include-1e9

clean:
	rm -rf build bin
