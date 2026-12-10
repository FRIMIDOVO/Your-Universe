#pragma once
#define CL_TARGET_OPENCL_VERSION 200

#include <CL/cl.h>

#include <cstddef>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>

// ============================================================================
//  Менеджер для работы с технологией OpenCL.
//
//  Инициализирует платформу, устройство, контекст и очередь команд.
//  Cобирает и хранит программы и их ядра, владеет ими на всё
//  время жизни. Предоставляет безопасные обёртки над типовыми операциями:
//  создание/освобождение буферов, синхронная и асинхронная запись/чтение,
//  установка аргументов ядра и b[] запуск с проверкой ошибок.
// ============================================================================
class OpenCLManager {
public:
    OpenCLManager();
    ~OpenCLManager();

    OpenCLManager(const OpenCLManager&) = delete;
    OpenCLManager& operator=(const OpenCLManager&) = delete;

    cl_context       getContext() const { return context_; }
    cl_command_queue getQueue()   const { return queue_; }
    void             finish_queue();

    // Управление буферами
    cl_mem createBuffer(size_t size, cl_mem_flags flags, void* host_ptr = nullptr);
    void   releaseBuffer(cl_mem& buffer);
    void   writeBuffer(cl_mem buffer, const void* ptr, size_t size);
    void   writeBufferAsync(cl_mem buffer, const void* ptr, size_t size);
    void   readBuffer (cl_mem buffer, void* ptr, size_t size);
    void   readBufferAsync(cl_mem buffer, void* ptr, size_t size);

    cl_kernel getKernel(const std::string& pipeline, const std::string& kernel) const;

    // Безопасная установка аргумента ядра
    static void setKernelArg(
        cl_kernel kernel,
        const std::string& kernel_name,
        cl_uint index,
        size_t size,
        const void* value
    );

    // Безопасный запуск ядра
    void enqueue(
        cl_kernel kernel,
        const std::string& kernel_name,
        size_t n_elements,
        size_t local_size
    );

private:
    struct Pipeline {
        cl_program program = nullptr;
        std::unordered_map<std::string, cl_kernel> kernels;
    };

    cl_platform_id   platform_ = nullptr;
    cl_device_id     device_   = nullptr;
    cl_context       context_  = nullptr;
    cl_command_queue queue_    = nullptr;

    std::unordered_map<std::string, Pipeline> pipelines_;

    void initialize();
    void loadPipeline(const std::string& name, const std::string& filename,
                      const std::vector<std::string>& kernel_names);

    static void checkError(cl_int err, const std::string& msg);
    std::string readKernelSource(const std::string& filename) const;
    cl_program  buildProgram(const std::string& filename);
    cl_kernel   createKernel(cl_program program, const std::string& kernel_name);
    void        releaseResources();
};