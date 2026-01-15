#include <icediffusion/filesystem/safetensors.h>
#include <spdlog/spdlog.h>
#include <nlohmann/json.hpp>

namespace IceDiffusion::FileSystem {
    SafeTensorsReader::SafeTensorsReader(FileReaderType type)
        : m_reader{IFileReader::Create(type)} {
        if (m_reader == nullptr) {
            spdlog::error("[SafetensorsReader] Cannot init reader for type %d", static_cast<int>(type));
        }
    }

    bool SafeTensorsReader::Open(const std::string& filename) {
        Close();

        if (!m_reader || !m_reader->Open(filename)) return false;
        if (!m_reader->IsGood()) return false;

        return parseMetadata();
    }

    void SafeTensorsReader::Close() {
        if (m_reader) {
            m_reader->Close();
        }
        m_data_blob_offset = 0;
        m_tensors.clear();
        m_metadata.clear();
    }

    const std::unordered_map<std::string, std::string>& SafeTensorsReader::GetMeta() const {
        return m_metadata;
    }

    // ======== 关键接口：零拷贝权重访问 ========
    std::unique_ptr<IFileView> SafeTensorsReader::ViewTensor(const TensorInfo& tensor) {
        return m_reader->View(
            m_data_blob_offset + tensor.data_offset,
            tensor.data_size
        );
    }

    bool SafeTensorsReader::parseMetadata() {
        // 1. 读 header_len
        auto lenView = m_reader->View(0, sizeof(uint64_t));
        if (!lenView) return false;

        uint64_t headerLen = 0;
        std::memcpy(&headerLen, lenView->GetRawPointer(), sizeof(uint64_t));

        // 2. 读 header JSON
        auto jsonView = m_reader->View(sizeof(uint64_t), headerLen);
        if (!jsonView) return false;

        if constexpr (constexpr bool exportToFile = false; exportToFile) {
            std::ofstream ofile{"export.json", std::ios_base::binary};
            ofile.write(jsonView->GetRawPointer(),headerLen);
        }

        nlohmann::json j = nlohmann::json::parse(jsonView->GetRawPointer(), jsonView->GetRawPointer() + headerLen);

        // 3. data blob 起始
        m_data_blob_offset = sizeof(uint64_t) + headerLen;
        m_total_size = 0;

        // 4. 解析
        for (auto& [key, val] : j.items()) {
            if (!key.compare("__metadata__")) {
                for (auto& [mk, mv] : val.items())
                    m_metadata[mk] = mv.get<std::string>();
                continue;
            }

            TensorInfo info{};
            info.dtype = parseDType(val["dtype"].get<std::string>());
            info.shape = val["shape"].get<std::vector<int64_t>>();

            auto offsets = val["data_offsets"];
            info.data_offset = offsets[0].get<std::size_t>();
            std::size_t end = offsets[1].get<std::size_t>();

            info.data_size = end - info.data_offset;
            m_total_size += info.data_size;

            m_tensors.emplace(key, std::move(info));
        }
        return true;
    }

    std::size_t SafeTensorsReader::getDTypeSize(TensorDType t) {
        switch (t) {
        case TensorDType::F16:  return 2;
        case TensorDType::BF16: return 2;
        case TensorDType::F32:  return 4;
        case TensorDType::I32:  return 4;
        case TensorDType::I64:  return 8;
        default: return 0;
        }
    }

    TensorDType SafeTensorsReader::parseDType(const std::string& s) {
        if (s == "F16")  return TensorDType::F16;
        if (s == "BF16") return TensorDType::BF16;
        if (s == "F32")  return TensorDType::F32;
        if (s == "I32")  return TensorDType::I32;
        if (s == "I64")  return TensorDType::I64;
        return TensorDType::UNKNOWN;
    }

    bool IceDiffusion::FileSystem::SafeTensorsReader::GetTensorInfo(const std::string key, TensorInfo* output) const
    {
        auto found = m_tensors.find(key);
        if (found == m_tensors.end()) return false;
        *output = found->second;
        return true;
    }

    std::vector<std::string> IceDiffusion::FileSystem::SafeTensorsReader::GetKeys() {
        std::vector<std::string> ret;
        ret.reserve(m_tensors.size());
        for (auto& [k, v] : m_tensors) {
            ret.push_back(k);
        }
        return ret;
    }

}