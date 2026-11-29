CXX = g++
CXXFLAGS = -O3 -Wall -Wextra -std=c++17 -fopenmp -Iinclude
LDFLAGS = -fopenmp -lpthread -lrt

SRC_COMMON = src/matrix.cpp src/lu_wavefront.cpp src/determinant.cpp src/linear_solver.cpp
OBJ_COMMON = $(SRC_COMMON:src/%.cpp=build/%.o)

TARGET = bin/lu_solver
TEST_TARGET = bin/run_tests
TEST_EXTRA_TARGET = bin/run_tests_extra

.PHONY: all clean test demo benchmark

all: $(TARGET) $(TEST_TARGET) $(TEST_EXTRA_TARGET)

build/%.o: src/%.cpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build:
	mkdir -p build bin

$(TARGET): $(OBJ_COMMON) build/main.o | build
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build/main.o: src/main.cpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TEST_TARGET): $(OBJ_COMMON) build/test_doolittle.o | build
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build/test_doolittle.o: tests/test_doolittle.cpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TEST_EXTRA_TARGET): build/matrix.o build/test_extra.o | build
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build/test_extra.o: tests/test_extra.cpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

test: $(TEST_TARGET) $(TEST_EXTRA_TARGET)
	@./$(TEST_TARGET)
	@./$(TEST_EXTRA_TARGET)

demo: $(TARGET)
	@./$(TARGET) --demo

benchmark: $(TARGET)
	@./$(TARGET) --size 256

clean:
	rm -rf build bin
