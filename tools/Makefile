CXX ?= c++
CXXFLAGS ?= -O3 -Wall -Wextra -Wpedantic
TARGET ?= prepare-graph
SRC := prepare_graph.cpp ../common/weighted_csr.cpp

.PHONY: all clean
all: $(TARGET)

$(TARGET): $(SRC) ../common/weighted_csr.h Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 $(SRC) $(LDFLAGS) $(LDLIBS) -o $@

clean:
	rm -f $(TARGET)
