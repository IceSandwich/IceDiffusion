#pragma once
#include "filereader.h"
#include <unordered_map>

namespace IceDiffusion {
	namespace FileSystem {
        enum class TensorDType {
            F16,
            F32,
            BF16,
            I64,
            I32,
            UNKNOWN
        };

        struct TensorInfo {
            TensorDType dtype;
            std::vector<int64_t> shape;
            std::size_t data_offset;   // œ‡∂‘”⁄ data blob
            std::size_t data_size;     // bytes
        };

        class SafeTensorsReader {
        public:
            explicit SafeTensorsReader(FileReaderType type = FileReaderType::Mapping);

            bool Open(const std::string& filename);
            void Close();
            const std::unordered_map<std::string, std::string>& GetMeta() const;
            std::unique_ptr<IFileView> ViewTensor(const TensorInfo& tensor);

            bool GetTensorInfo(const std::string key, TensorInfo* output) const;
            std::size_t GetTotalSize() const { return m_total_size; };
            std::vector<std::string> GetKeys();

        private:
            bool parseMetadata();
            static std::size_t getDTypeSize(TensorDType t);
            static TensorDType parseDType(const std::string& s);

        private:
            std::unique_ptr<IFileReader> m_reader;
            std::unordered_map<std::string, TensorInfo> m_tensors;
            std::unordered_map<std::string, std::string> m_metadata;
            std::size_t m_data_blob_offset = 0;
            std::size_t m_total_size = 0;
        };

	}
}