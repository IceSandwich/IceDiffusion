#pragma once
#include <iostream>
#include <unordered_map>
#include <vector>
#include <string>
#include <utility>  // for std::pair
#include <exception>
#include <map>

namespace IceDiffusion {
    namespace Utils {

        template <typename KeyType, typename ValueType>
        class OrderedMap {
        private:
            std::unordered_map<KeyType, uint32_t> m_index;  // 存储键对应在 m_storage 中的位置
            std::vector<std::pair<KeyType, ValueType>> m_storage;  // 存储键值对，保持插入顺序
            static constexpr bool valueTypeIsPointer = std::is_pointer_v<ValueType>;

        public:
            // 插元素
            void insert(const KeyType& key, const ValueType& value) {
                // 检查是否已经存在该键
                auto it = m_index.find(key);
                if (it == m_index.end()) {
                    // 键不存在，添加到存储中
                    m_storage.push_back(std::make_pair(key, value));
                    // 更新索引映射，记录键的存储位置
                    m_index[key] = m_storage.size() - 1;
                }
                else {
                    // 键存在，更新对应位置的值
                    m_storage[it->second].second = value;
                }
            }

            // 查找元素
            //bool Find(const KeyType& key, ValueType& value) const {
            //    auto it = m_index.find(key);
            //    if (it != m_index.end()) {
            //        value = m_storage[it->second].second;
            //        return true;
            //    }
            //    return false;
            //}
            auto find(const KeyType& key) const {
                auto it = m_index.find(key);
                if (it != m_index.end()) {
                    return m_storage.begin() + it->second;
                }
                return m_storage.end();
            }

            // 使用 operator[] 来访问元素
            ValueType& operator[](const KeyType& key) {
                auto it = m_index.find(key);
                if (it == m_index.end()) {
                    // 键不存在，插入新元素并记录其位置
                    m_storage.push_back(std::make_pair(key, ValueType()));  // 默认构造 ValueType
                    m_index[key] = m_storage.size() - 1;
                }
                return m_storage[m_index[key]].second;  // 返回值的引用
            }

            auto begin() {
                return m_storage.begin();
            }
            auto end() {
                return m_storage.end();
            }

            // 获取元素数量
            size_t size() const {
                return m_storage.size();
            }

            // 清空容器
            void clear() {
                m_index.clear();
                m_storage.clear();
            }
        };

    }
}