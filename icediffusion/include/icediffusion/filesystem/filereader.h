#pragma once
#include <string>
#include <memory>
#include <vector>
#include <fstream>

namespace IceDiffusion {
	namespace FileSystem {
		enum FileReaderType {
			Direct,
			Mapping,
		};

		struct IFileView {
			virtual ~IFileView() = default;
			virtual char* GetRawPointer() = 0;
		};

		struct IFileReader {
			virtual ~IFileReader() = default;
			virtual bool Open(const std::string& filename) = 0;
			virtual void Close() = 0;
			virtual bool IsGood() const = 0;
			virtual std::unique_ptr<IFileView> View(const std::size_t offset, const std::size_t len) = 0;

			static std::unique_ptr<IFileReader> Create(const FileReaderType type);
		};
    }
}

namespace IceDiffusion {
    namespace FileSystem {
        class DirectFileView : public IFileView {
        public:
            DirectFileView(std::vector<char>&& buffer);
            virtual char* GetRawPointer() override;
        private:
            std::vector<char> m_buffer;
        };

        class DirectFileReader : public IFileReader {
        public:
            DirectFileReader() = default;
            ~DirectFileReader() override;

            bool Open(const std::string& filename) override;

            void Close() override;

            bool IsGood() const override;

            std::unique_ptr<IFileView> View(std::size_t offset, std::size_t len) override;

        private:
            std::FILE* m_file{ nullptr };
        };
	}
}

namespace IceDiffusion {
    namespace FileSystem {
        class MappingFileView : public IFileView {
        public:
            MappingFileView(char* base, char* ptr, std::size_t mapLen);
            virtual char* GetRawPointer() override;
            virtual ~MappingFileView() override;
        private:
            char* m_base;
            char* m_pointer;
            std::size_t m_mapLen;
        };


        class MappingFileReader : public IFileReader {
        public:
            MappingFileReader();
            ~MappingFileReader() override;

            virtual bool Open(const std::string& filename) override;
            virtual void Close() override;
            virtual bool IsGood() const override;
            virtual std::unique_ptr<IFileView> View(std::size_t offset, std::size_t len) override;

        private:
            void* m_file;
            void* m_mapping = nullptr;
            std::size_t m_gran;
        };
    }
}