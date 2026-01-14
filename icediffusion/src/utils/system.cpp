#include <icediffusion/utils/system.h>
#include <cuda_runtime.h>
#include <Windows.h>

namespace IceDiffusion {
	namespace Utils {
        inline MemInfo System::GetCudaMemInfo() {
            MemInfo ret;

            // 获取当前CUDA设备的剩余显存和总显存
            cudaError_t err = cudaMemGetInfo(&ret.FreeMem, &ret.TotalMem);

            if (err != cudaSuccess) {
                ret.Error = cudaGetErrorString(err);
            }

            return ret;
        }
        inline MemInfo System::GetSystemMemInfo() {
            MemInfo ret;

            MEMORYSTATUSEX statex;
            statex.dwLength = sizeof(MEMORYSTATUSEX);

            if (GlobalMemoryStatusEx(&statex)) {
                ret.FreeMem = statex.ullAvailPhys;
                ret.TotalMem = statex.ullTotalPhys;
            }
            else {
                ret.Error = "Error getting memory status";
            }
            return ret;
        }
    }
}