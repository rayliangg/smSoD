CXXFLAGS := -std=c++17 -O3 -Wall -fopenmp -MMD -MP

SRCS    := $(wildcard *.cpp)
OBJS    := $(SRCS:.cpp=.o)

TARGET  := main

.PHONY: all gpu clean
all: $(TARGET)

# gpu version: every mpm pair is scored on the gpu with thrust,
# the rest uses all cpu cores with openmp (needs nvcc)
gpu:
	nvcc -std=c++17 -O3 -DUSE_GPU -Xcompiler -fopenmp $(SRCS) gpu_mpm.cu -o main_gpu

$(TARGET): $(OBJS)
	$(CXX) -fopenmp $(OBJS) -o $@

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(TARGET) main_gpu $(OBJS) $(OBJS:.o=.d)

# rebuild a .o when a header it uses changes
-include $(OBJS:.o=.d)
