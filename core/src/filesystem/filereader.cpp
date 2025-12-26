#include <icediffusion/filesystem/filereader.h>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace IceDiffusion::FileSystem {
	std::unique_ptr<IFileReader> IFileReader::Create(FileReaderType type) {
		switch (type) {
		case FileReaderType::Direct:
			return std::make_unique<DirectFileReader>();
		case FileReaderType::Mapping:
			return std::make_unique<MappingFileReader>();
		default:
			return nullptr;
		}
	}

	DirectFileView::DirectFileView(std::vector<char>&& buffer) : m_buffer(std::move(buffer)) {

	}

	char* DirectFileView::GetRawPointer() {
		return m_buffer.data();
	}


	DirectFileReader::~DirectFileReader() { 
		Close();
	}

	bool DirectFileReader::Open(const std::string& filename) {
		Close();
		m_file = std::fopen(filename.c_str(), "rb");
		return m_file != nullptr;
	}

	void DirectFileReader::Close() {
		if (m_file) {
			std::fclose(m_file);
			m_file = nullptr;
		}
	}

	bool DirectFileReader::IsGood() const {
		return m_file != nullptr;
	}

	std::unique_ptr<IFileView> DirectFileReader::View(std::size_t offset, std::size_t len) {
		if (!m_file) return nullptr;

		if (std::fseek(m_file, static_cast<long>(offset), SEEK_SET) != 0)
			return nullptr;

		std::vector<char> buffer(len);
		size_t readBytes = std::fread(buffer.data(), 1, len, m_file);
		buffer.resize(readBytes);

		return std::make_unique<DirectFileView>(std::move(buffer));
	}

	MappingFileView::MappingFileView(char* base, char* ptr, std::size_t mapLen)
		: m_base(base), m_pointer{ ptr }, m_mapLen{mapLen} {

	}

	char* MappingFileView::GetRawPointer() {
		return m_pointer;
	}

	MappingFileView::~MappingFileView() {
		if (m_base) {
#ifdef _WIN32
			UnmapViewOfFile(m_base);
#else
			munmap(m_base, m_mapLen);
#endif
		}
	}

	MappingFileReader::MappingFileReader(): m_mapping{nullptr} {
#ifdef _WIN32
		SYSTEM_INFO sysInfo;
		GetSystemInfo(&sysInfo);
		m_gran = sysInfo.dwAllocationGranularity;

		m_file = INVALID_HANDLE_VALUE;
#else
		m_gran = sysconf(_SC_PAGE_SIZE);

		m_file = nullptr;
#endif
	}

	MappingFileReader::~MappingFileReader() { 
		Close();
	}

	bool MappingFileReader::Open(const std::string& filename) {
		Close();

#ifdef _WIN32
		m_file = CreateFileA(filename.c_str(), GENERIC_READ,
							 FILE_SHARE_READ, nullptr,
							 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
		if (m_file == INVALID_HANDLE_VALUE)
			return false;

		m_mapping = CreateFileMappingA(
			m_file, nullptr, PAGE_READONLY, 0, 0, nullptr);

		return m_mapping != nullptr;
#else
		int m_fd = open(filename.c_str(), O_RDONLY);
		if (m_fd < 0) return false;
		m_file = static_cast<void*>(m_fd);

		struct stat st {};
		if (fstat(m_fd, &st) != 0) {
			close(m_fd);
			m_file = nullptr;
			return false;
		}
		return true;
#endif
	}

	void MappingFileReader::Close() {
#ifdef _WIN32
		if (m_mapping) {
			CloseHandle(m_mapping);
			m_mapping = nullptr;
		}

		if (m_file != INVALID_HANDLE_VALUE) {
			CloseHandle(m_file);
			m_file = INVALID_HANDLE_VALUE;
		}
#else
		int m_fd = static_cast<int>(m_file);
		if (m_fd >= 0) {
			close(m_fd);
			m_file = nullptr;
		}
#endif
	}

	bool MappingFileReader::IsGood() const {
#ifdef _WIN32
		return m_file != INVALID_HANDLE_VALUE && m_mapping != nullptr;
#else
		return static_cast<int>(m_file) >= 0;
#endif
	}

	std::unique_ptr<IFileView> MappingFileReader::View(std::size_t offset, std::size_t len) {
		if (!IsGood()) return nullptr;

#ifdef _WIN32
		std::size_t alignedOffset = (offset / m_gran) * m_gran;
		std::size_t delta = offset - alignedOffset;
		std::size_t mapSize = delta + len;

		char* base = static_cast<char*>(
			MapViewOfFile(m_mapping, FILE_MAP_READ,
						  static_cast<DWORD>(alignedOffset >> 32),
						  static_cast<DWORD>(alignedOffset & 0xffffffff),
						  mapSize));

		if (!base) return nullptr;

		return std::make_unique<MappingFileView>(
			base, base + delta, mapSize);

#else
		std::size_t alignedOffset = (offset / m_gran) * m_gran;
		std::size_t delta = offset - alignedOffset;
		std::size_t mapSize = delta + len;

		char* base = static_cast<char*>(
			mmap(nullptr, mapSize, PROT_READ,
				 MAP_PRIVATE, m_fd, alignedOffset));

		if (base == MAP_FAILED) return nullptr;

		return std::make_unique<MappingFileView>(
			base, base + delta, mapSize);
#endif
	}


}