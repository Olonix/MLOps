CXX=g++
CXXFLAGS=-O3 -Wall -shared -std=c++14 -fPIC $(shell python3 -m pybind11 --includes)
SUFFIX=$(shell python3-config --extension-suffix)
SRC_DIR=src
TARGET=matrix_ops$(SUFFIX)

all: $(TARGET)

$(TARGET): $(SRC_DIR)/matrix_ops.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(TARGET)