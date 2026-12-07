/*
 * vulkan-timeline-submit-bench.cpp
 *
 * Same-process A/B/C submission benchmark on Vulkan (RX 7800 XT / Mesa RADV)
 * using Vulkan timeline semaphores (matching P18-P21 ownership discipline):
 *
 *   1. sync    — 1 dispatch per command buffer + vkQueueSubmit + timeline wait
 *   2. chained — K dependent dispatches chained into 1 command buffer with
 *                compute barriers, 1 vkQueueSubmit + 1 timeline wait
 *   3. ring2   — 2-slot ring of command buffers & storage buffers; records and
 *                submits batch N+1 while batch N is still in flight on GPU,
 *                waiting on batch N's timeline value after doorbell submit
 *
 * Numerical correctness against an exact CPU oracle is verified for every mode
 * before reporting measured timings.
 */

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct PushConstants {
    uint32_t count;
    uint32_t step_index;
    float scale;
    float bias;
};

struct Config {
    std::string spv_path;
    uint32_t elements = 4096;       // 64 workgroups @ local_size_x=64 (<= 128 small launch regime)
    uint32_t steps_per_batch = 64;  // dependent dispatches per batch
    uint32_t batches = 16;          // batches per measured round
    uint32_t rounds = 3;            // interleaved A/B/C rounds
    uint32_t warmup_batches = 4;
};

void die(const char* msg, VkResult res = VK_SUCCESS) {
    if (res != VK_SUCCESS) {
        std::fprintf(stderr, "FATAL: %s (VkResult=%d)\n", msg, static_cast<int>(res));
    } else {
        std::fprintf(stderr, "FATAL: %s\n", msg);
    }
    std::exit(2);
}

#define VK_CHECK(expr)                               \
    do {                                             \
        VkResult _r = (expr);                        \
        if (_r != VK_SUCCESS) die(#expr, _r);        \
    } while (0)

std::vector<uint32_t> read_spv(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) die("failed to open SPIR-V file");
    std::streamsize sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) die("invalid SPIR-V size");
    ifs.seekg(0, std::ios::beg);
    std::vector<uint32_t> data(static_cast<size_t>(sz) / 4);
    if (!ifs.read(reinterpret_cast<char*>(data.data()), sz)) die("failed to read SPIR-V");
    return data;
}

uint32_t find_memory_type(
    const VkPhysicalDeviceMemoryProperties& mem_props,
    uint32_t type_bits,
    VkMemoryPropertyFlags required) {
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            (mem_props.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    die("no suitable Vulkan memory type found");
    return 0;
}

std::vector<float> make_initial_data(uint32_t count) {
    std::vector<float> v(count);
    for (uint32_t i = 0; i < count; ++i) {
        v[i] = static_cast<float>((i % 97u) + 1u) * 0.01f;
    }
    return v;
}

void step_params(uint32_t step, float& scale, float& bias) {
    // Keep values bounded across 64 steps so FP32 error stays tiny and deterministic.
    scale = (step % 2u == 0u) ? 0.995f : 1.004f;
    bias = 0.0025f * static_cast<float>((step % 7u) + 1u);
}

std::vector<float> compute_cpu_oracle(const std::vector<float>& init, uint32_t steps) {
    std::vector<float> cur = init;
    for (uint32_t s = 0; s < steps; ++s) {
        float scale = 0.0f;
        float bias = 0.0f;
        step_params(s, scale, bias);
        for (uint32_t idx = 0; idx < cur.size(); ++idx) {
            float lane_bias = bias + static_cast<float>((idx + s) & 15u) * 0.000125f;
            cur[idx] = cur[idx] * scale + lane_bias;
        }
    }
    return cur;
}

double max_abs_diff(const std::vector<float>& a, const float* b) {
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > worst) worst = d;
    }
    return worst;
}

struct Slot {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    float* mapped = nullptr;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint64_t inflight_value = 0;
};

struct ModeMetrics {
    std::vector<double> round_ms_per_batch;
    double mean_ms_per_batch = 0.0;
    double mean_us_per_dispatch = 0.0;
    double max_abs_error = 0.0;
    bool oracle_pass = true;
};

struct BenchContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkDescriptorSetLayout ds_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkSemaphore timeline = VK_NULL_HANDLE;
    uint64_t timeline_value = 0;
    Slot slots[2];
    std::string device_name;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    size_t buffer_bytes = 0;

    void wait_timeline(uint64_t val) {
        if (val == 0) return;
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &timeline;
        wi.pValues = &val;
        VK_CHECK(vkWaitSemaphores(device, &wi, 10ULL * 1000ULL * 1000ULL * 1000ULL));
    }

    uint64_t submit_cmd(VkCommandBuffer cmd) {
        uint64_t signal_val = ++timeline_value;
        VkTimelineSemaphoreSubmitInfo tsi{};
        tsi.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.signalSemaphoreValueCount = 1;
        tsi.pSignalSemaphoreValues = &signal_val;

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.pNext = &tsi;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &timeline;
        VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        return signal_val;
    }

    void record_single_step(Slot& slot, uint32_t count, uint32_t step) {
        VK_CHECK(vkResetCommandBuffer(slot.cmd, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(slot.cmd, &bi));
        vkCmdBindPipeline(slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(
            slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &slot.desc_set, 0, nullptr);
        PushConstants pc{};
        pc.count = count;
        pc.step_index = step;
        step_params(step, pc.scale, pc.bias);
        vkCmdPushConstants(
            slot.cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        uint32_t groups = (count + 63u) / 64u;
        vkCmdDispatch(slot.cmd, groups, 1, 1);
        VK_CHECK(vkEndCommandBuffer(slot.cmd));
    }

    void record_chained_batch(Slot& slot, uint32_t count, uint32_t steps) {
        VK_CHECK(vkResetCommandBuffer(slot.cmd, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(slot.cmd, &bi));
        vkCmdBindPipeline(slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(
            slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout, 0, 1, &slot.desc_set, 0, nullptr);
        uint32_t groups = (count + 63u) / 64u;

        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

        for (uint32_t s = 0; s < steps; ++s) {
            PushConstants pc{};
            pc.count = count;
            pc.step_index = s;
            step_params(s, pc.scale, pc.bias);
            vkCmdPushConstants(
                slot.cmd, pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(slot.cmd, groups, 1, 1);
            if (s + 1u < steps) {
                vkCmdPipelineBarrier(
                    slot.cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    &barrier,
                    0,
                    nullptr,
                    0,
                    nullptr);
            }
        }
        VK_CHECK(vkEndCommandBuffer(slot.cmd));
    }

    double run_sync_round(
        const Config& cfg,
        const std::vector<float>& init,
        const std::vector<float>& oracle,
        uint32_t batch_count,
        double& worst_err) {
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t b = 0; b < batch_count; ++b) {
            std::memcpy(slots[0].mapped, init.data(), buffer_bytes);
            for (uint32_t s = 0; s < cfg.steps_per_batch; ++s) {
                record_single_step(slots[0], cfg.elements, s);
                uint64_t tv = submit_cmd(slots[0].cmd);
                wait_timeline(tv);
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        worst_err = std::max(worst_err, max_abs_diff(oracle, slots[0].mapped));
        double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return total_ms / static_cast<double>(batch_count);
    }

    double run_chained_round(
        const Config& cfg,
        const std::vector<float>& init,
        const std::vector<float>& oracle,
        uint32_t batch_count,
        double& worst_err) {
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t b = 0; b < batch_count; ++b) {
            std::memcpy(slots[0].mapped, init.data(), buffer_bytes);
            record_chained_batch(slots[0], cfg.elements, cfg.steps_per_batch);
            uint64_t tv = submit_cmd(slots[0].cmd);
            wait_timeline(tv);
        }
        auto t1 = std::chrono::steady_clock::now();
        worst_err = std::max(worst_err, max_abs_diff(oracle, slots[0].mapped));
        double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return total_ms / static_cast<double>(batch_count);
    }

    double run_ring2_round(
        const Config& cfg,
        const std::vector<float>& init,
        const std::vector<float>& oracle,
        uint32_t batch_count,
        double& worst_err) {
        slots[0].inflight_value = 0;
        slots[1].inflight_value = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t b = 0; b < batch_count; ++b) {
            uint32_t cur = b & 1u;
            uint32_t prev = cur ^ 1u;
            // Ensure `cur` slot is idle before overwriting its staging buffer & cmd buffer.
            if (slots[cur].inflight_value != 0) {
                wait_timeline(slots[cur].inflight_value);
                slots[cur].inflight_value = 0;
            }
            std::memcpy(slots[cur].mapped, init.data(), buffer_bytes);
            record_chained_batch(slots[cur], cfg.elements, cfg.steps_per_batch);
            // Ring doorbell for `cur` while `prev` may still be running on GPU.
            slots[cur].inflight_value = submit_cmd(slots[cur].cmd);
            // Drain `prev` after submitting `cur` so CPU/GPU overlap across batches.
            if (b > 0 && slots[prev].inflight_value != 0) {
                wait_timeline(slots[prev].inflight_value);
                slots[prev].inflight_value = 0;
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (slots[i].inflight_value != 0) {
                wait_timeline(slots[i].inflight_value);
                slots[i].inflight_value = 0;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        // Verify numerical parity outside the timed loop (same fairness across all 3 modes).
        worst_err = std::max(worst_err, max_abs_diff(oracle, slots[0].mapped));
        if (batch_count > 1) {
            worst_err = std::max(worst_err, max_abs_diff(oracle, slots[1].mapped));
        }
        double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return total_ms / static_cast<double>(batch_count);
    }

    void init(const Config& cfg) {
        buffer_bytes = static_cast<size_t>(cfg.elements) * sizeof(float);

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "vulkan-timeline-submit-bench";
        app.apiVersion = VK_API_VERSION_1_2;

        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));

        uint32_t dev_count = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_count, nullptr));
        if (dev_count == 0) die("no Vulkan physical devices found");
        std::vector<VkPhysicalDevice> devs(dev_count);
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_count, devs.data()));

        phys = devs[0];
        for (auto d : devs) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                phys = d;
                break;
            }
        }
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        device_name = props.deviceName;
        vendor_id = props.vendorID;
        device_id = props.deviceID;

        uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qf_count, qfs.data());
        bool found_qf = false;
        for (uint32_t i = 0; i < qf_count; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                queue_family = i;
                found_qf = true;
                break;
            }
        }
        if (!found_qf) die("no compute queue family");

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;

        VkPhysicalDeviceTimelineSemaphoreFeatures ts_feat{};
        ts_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
        ts_feat.timelineSemaphore = VK_TRUE;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &ts_feat;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        vkGetDeviceQueue(device, queue_family, 0, &queue);

        VkSemaphoreTypeCreateInfo stci{};
        stci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        stci.initialValue = 0;
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &stci;
        VK_CHECK(vkCreateSemaphore(device, &sci, nullptr, &timeline));

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family;
        VK_CHECK(vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool));

        VkDescriptorSetLayoutBinding binding{};
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 1;
        dslci.pBindings = &binding;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &dslci, nullptr, &ds_layout));

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(PushConstants);
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &ds_layout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        VK_CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &pipe_layout));

        auto spv = read_spv(cfg.spv_path);
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv.size() * sizeof(uint32_t);
        smci.pCode = spv.data();
        VK_CHECK(vkCreateShaderModule(device, &smci, nullptr, &shader));

        VkComputePipelineCreateInfo cp{};
        cp.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp.stage.module = shader;
        cp.stage.pName = "main";
        cp.layout = pipe_layout;
        VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp, nullptr, &pipeline));

        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = 2;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 2;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_size;
        VK_CHECK(vkCreateDescriptorPool(device, &dpci, nullptr, &desc_pool));

        VkPhysicalDeviceMemoryProperties mem_props{};
        vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 2;
        VkCommandBuffer cmds[2];
        VK_CHECK(vkAllocateCommandBuffers(device, &cbai, cmds));

        VkDescriptorSetLayout layouts[2] = {ds_layout, ds_layout};
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool;
        dsai.descriptorSetCount = 2;
        dsai.pSetLayouts = layouts;
        VkDescriptorSet sets[2];
        VK_CHECK(vkAllocateDescriptorSets(device, &dsai, sets));

        for (int i = 0; i < 2; ++i) {
            slots[i].cmd = cmds[i];
            slots[i].desc_set = sets[i];

            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = buffer_bytes;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VK_CHECK(vkCreateBuffer(device, &bci, nullptr, &slots[i].buffer));

            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(device, slots[i].buffer, &req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = find_memory_type(
                mem_props,
                req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            VK_CHECK(vkAllocateMemory(device, &mai, nullptr, &slots[i].memory));
            VK_CHECK(vkBindBufferMemory(device, slots[i].buffer, slots[i].memory, 0));
            void* ptr = nullptr;
            VK_CHECK(vkMapMemory(device, slots[i].memory, 0, buffer_bytes, 0, &ptr));
            slots[i].mapped = static_cast<float*>(ptr);

            VkDescriptorBufferInfo dbi{};
            dbi.buffer = slots[i].buffer;
            dbi.offset = 0;
            dbi.range = buffer_bytes;
            VkWriteDescriptorSet wds{};
            wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wds.dstSet = slots[i].desc_set;
            wds.dstBinding = 0;
            wds.descriptorCount = 1;
            wds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wds.pBufferInfo = &dbi;
            vkUpdateDescriptorSets(device, 1, &wds, 0, nullptr);
        }
    }

    void destroy() {
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
            for (int i = 0; i < 2; ++i) {
                if (slots[i].mapped) vkUnmapMemory(device, slots[i].memory);
                if (slots[i].buffer) vkDestroyBuffer(device, slots[i].buffer, nullptr);
                if (slots[i].memory) vkFreeMemory(device, slots[i].memory, nullptr);
            }
            if (desc_pool) vkDestroyDescriptorPool(device, desc_pool, nullptr);
            if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
            if (shader) vkDestroyShaderModule(device, shader, nullptr);
            if (pipe_layout) vkDestroyPipelineLayout(device, pipe_layout, nullptr);
            if (ds_layout) vkDestroyDescriptorSetLayout(device, ds_layout, nullptr);
            if (cmd_pool) vkDestroyCommandPool(device, cmd_pool, nullptr);
            if (timeline) vkDestroySemaphore(device, timeline, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
        }
    }
};

double mean_of(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / static_cast<double>(v.size());
}

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (char c : in) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--spv" && i + 1 < argc) cfg.spv_path = argv[++i];
        else if (a == "--elements" && i + 1 < argc) cfg.elements = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--steps" && i + 1 < argc) cfg.steps_per_batch = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--batches" && i + 1 < argc) cfg.batches = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--rounds" && i + 1 < argc) cfg.rounds = static_cast<uint32_t>(std::stoul(argv[++i]));
        else {
            std::fprintf(stderr, "Usage: %s --spv PATH [--elements N] [--steps K] [--batches B] [--rounds R]\n", argv[0]);
            return 2;
        }
    }
    if (cfg.spv_path.empty()) {
        std::fprintf(stderr, "--spv is required\n");
        return 2;
    }

    BenchContext ctx;
    ctx.init(cfg);

    const auto init_data = make_initial_data(cfg.elements);
    const auto oracle = compute_cpu_oracle(init_data, cfg.steps_per_batch);

    constexpr double kTol = 1e-4;
    double warmup_err = 0.0;
    (void)ctx.run_sync_round(cfg, init_data, oracle, cfg.warmup_batches, warmup_err);
    (void)ctx.run_chained_round(cfg, init_data, oracle, cfg.warmup_batches, warmup_err);
    (void)ctx.run_ring2_round(cfg, init_data, oracle, cfg.warmup_batches, warmup_err);

    ModeMetrics sync_m, chained_m, ring2_m;
    for (uint32_t r = 0; r < cfg.rounds; ++r) {
        double err_sync = 0.0, err_chain = 0.0, err_ring = 0.0;
        sync_m.round_ms_per_batch.push_back(
            ctx.run_sync_round(cfg, init_data, oracle, cfg.batches, err_sync));
        chained_m.round_ms_per_batch.push_back(
            ctx.run_chained_round(cfg, init_data, oracle, cfg.batches, err_chain));
        ring2_m.round_ms_per_batch.push_back(
            ctx.run_ring2_round(cfg, init_data, oracle, cfg.batches, err_ring));
        sync_m.max_abs_error = std::max(sync_m.max_abs_error, err_sync);
        chained_m.max_abs_error = std::max(chained_m.max_abs_error, err_chain);
        ring2_m.max_abs_error = std::max(ring2_m.max_abs_error, err_ring);
    }

    auto finalize = [&](ModeMetrics& m) {
        m.mean_ms_per_batch = mean_of(m.round_ms_per_batch);
        m.mean_us_per_dispatch = (m.mean_ms_per_batch * 1000.0) / static_cast<double>(cfg.steps_per_batch);
        m.oracle_pass = (m.max_abs_error <= kTol);
    };
    finalize(sync_m);
    finalize(chained_m);
    finalize(ring2_m);

    const bool all_oracle_pass = sync_m.oracle_pass && chained_m.oracle_pass && ring2_m.oracle_pass;
    const double speedup_chained = sync_m.mean_ms_per_batch / std::max(chained_m.mean_ms_per_batch, 1e-9);
    const double speedup_ring2 = sync_m.mean_ms_per_batch / std::max(ring2_m.mean_ms_per_batch, 1e-9);
    const double speedup_ring2_vs_chained = chained_m.mean_ms_per_batch / std::max(ring2_m.mean_ms_per_batch, 1e-9);

    auto fmt_mode = [](const ModeMetrics& m) {
        std::ostringstream os;
        os << std::fixed << std::setprecision(6);
        os << "{\"mean_ms_per_batch\":" << m.mean_ms_per_batch
           << ",\"mean_us_per_dispatch\":" << m.mean_us_per_dispatch
           << ",\"max_abs_error\":" << std::scientific << m.max_abs_error << std::fixed
           << ",\"oracle_pass\":" << (m.oracle_pass ? "true" : "false")
           << ",\"round_ms_per_batch\":[";
        for (size_t i = 0; i < m.round_ms_per_batch.size(); ++i) {
            if (i) os << ",";
            os << m.round_ms_per_batch[i];
        }
        os << "]}";
        return os.str();
    };

    std::ostringstream out;
    out << std::fixed << std::setprecision(6);
    out << "VULKAN_TIMELINE_SUBMIT_BENCH={"
        << "\"device_name\":\"" << json_escape(ctx.device_name) << "\","
        << "\"vendor_id\":" << ctx.vendor_id << ","
        << "\"device_id\":" << ctx.device_id << ","
        << "\"elements\":" << cfg.elements << ","
        << "\"workgroups\":" << ((cfg.elements + 63u) / 64u) << ","
        << "\"steps_per_batch\":" << cfg.steps_per_batch << ","
        << "\"batches_per_round\":" << cfg.batches << ","
        << "\"rounds\":" << cfg.rounds << ","
        << "\"all_oracle_pass\":" << (all_oracle_pass ? "true" : "false") << ","
        << "\"modes\":{"
        << "\"sync\":" << fmt_mode(sync_m) << ","
        << "\"chained\":" << fmt_mode(chained_m) << ","
        << "\"ring2\":" << fmt_mode(ring2_m) << "},"
        << "\"speedup_chained_vs_sync\":" << speedup_chained << ","
        << "\"speedup_ring2_vs_sync\":" << speedup_ring2 << ","
        << "\"speedup_ring2_vs_chained\":" << speedup_ring2_vs_chained
        << "}";
    std::cout << out.str() << "\n";

    ctx.destroy();
    return all_oracle_pass ? 0 : 1;
}
