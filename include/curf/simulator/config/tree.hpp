// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief ParamTree: an owning, ordered parameter tree that application code builds in memory.
 *
 * A ParamTree holds null, boolean, integer, real, string, list and object
 * values; an object is an ordered map whose entries keep insertion order.
 * view() returns the borrowed Params that the config API reads, for example
 * config::copy_params, config::normalize_params and config::validate_params.
 *
 * Everything here is inline over standard containers and compiled into the
 * caller's own code. Its only exceptions are those of the containers
 * (std::bad_alloc, std::length_error), so no exception ever crosses a cuRF
 * library boundary.
 */
#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <curf/simulator/config/schema.hpp>
#include <initializer_list>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace curf {
  namespace detail {
    /** Character types; they never become ParamTree integers. */
    template <class T>
    concept ParamCharacter =
        std::same_as<T, char> || std::same_as<T, wchar_t> || std::same_as<T, char8_t> ||
        std::same_as<T, char16_t> || std::same_as<T, char32_t>;

    /**
     * Integer types whose every value fits std::int64_t: signed types and
     * unsigned types narrower than 64 bits, excluding bool and characters.
     */
    template <class T>
    concept ParamInteger = std::integral<T> && !std::same_as<T, bool> && !ParamCharacter<T> &&
                           (std::is_signed_v<T> || sizeof(T) < sizeof(std::int64_t));
  }  // namespace detail

  /**
   * Owning parameter value. A default-constructed tree is null. Implicit
   * constructors make a boolean from bool, an integer from any signed integer
   * type or unsigned type narrower than 64 bits (so 0 and 1 are integers), a
   * real from double or float, and a string from text (const char*, char*,
   * std::string, std::string_view). Unsigned 64-bit types and character
   * types do not convert: a value above INT64_MAX has no integer form, so
   * callers carry such a word as text. Other pointers (u8"...", L"...", the
   * address of a number) do not convert either.
   *
   * set() on a value that is not an object, and push() on a value that is not
   * a list, first turn it into an empty object or list, discarding the
   * previous value; both then proceed as usual. On a named tree they return
   * *this; on a temporary they return the tree by value (moved), so
   * `ParamTree t = ParamTree::object().set("a", 1).set("b", 2);` copies
   * nothing and no reference to the temporary can outlive it.
   *
   * Copies are deep and independent; a moved-from tree is null.
   *
   * Threading: view() writes index arrays stored in the tree, so a tree must
   * not be used from several threads at once, even through const calls.
   */
  class ParamTree {
   public:
    /** A null value. */
    ParamTree() noexcept = default;

    /**
     * A boolean value, from bool alone: a pointer, which would convert to bool,
     * is refused at compile time.
     */
    template <std::same_as<bool> T>
    ParamTree(T value) noexcept : kind_(ParamKind::boolean), boolean_(value) {}

    /** An integer value; every value of `T` is represented exactly. */
    template <detail::ParamInteger T>
    ParamTree(T value) noexcept : kind_(ParamKind::integer), integer_(value) {}

    /** Refused at compile time: unsigned 64-bit values may not fit and characters are text. */
    template <std::integral T>
      requires(!std::same_as<T, bool> && !detail::ParamInteger<T>)
    ParamTree(T value) = delete;

    /** A real value; nonfinite values are kept here and refused by the config API. */
    ParamTree(double value) noexcept : kind_(ParamKind::real), real_(value) {}

    /** A string value holding a copy of the NUL-terminated `text`; null gives an empty string. */
    ParamTree(const char* text) : kind_(ParamKind::string), string_(text ? text : "") {}

    /** A string value holding a copy of `text`. */
    ParamTree(std::string_view text) : kind_(ParamKind::string), string_(text) {}

    /** A string value that takes `text`. */
    ParamTree(std::string text) noexcept : kind_(ParamKind::string), string_(std::move(text)) {}

    /** Refused at compile time; a null value is ParamTree(). */
    ParamTree(std::nullptr_t) = delete;

    /** Deep copy, independent of `other`. */
    ParamTree(const ParamTree& other)
        : kind_(other.kind_),
          boolean_(other.boolean_),
          integer_(other.integer_),
          real_(other.real_),
          string_(other.string_),
          items_(other.items_),
          entries_(other.entries_) {}
    /** Takes the contents of `other`, which becomes null. */
    ParamTree(ParamTree&& other) noexcept { swap(other); }
    /** Deep copy, independent of `other`. */
    ParamTree& operator=(const ParamTree& other) {
      if (this != &other) ParamTree(other).swap(*this);
      return *this;
    }
    /** Takes the contents of `other`, which becomes null. */
    ParamTree& operator=(ParamTree&& other) noexcept {
      if (this != &other) {
        ParamTree taken(std::move(other));
        swap(taken);
      }
      return *this;
    }
    ~ParamTree() = default;

    /** A list holding copies of `items` in order; empty by default. */
    static ParamTree list(std::initializer_list<ParamTree> items = {}) {
      ParamTree result;
      result.kind_ = ParamKind::list;
      result.items_.assign(items.begin(), items.end());
      return result;
    }

    /** An empty object (ordered map). */
    static ParamTree object() noexcept {
      ParamTree result;
      result.kind_ = ParamKind::object;
      return result;
    }

    /**
     * Deep copy of a borrowed value, keeping kinds, values and field order.
     * `value` is read only during the call. It must be acyclic, and its depth
     * is the recursion depth of this call, so it must be well-formed in depth
     * as a config::Document value is. Duplicate object keys are kept in order;
     * set and find then act on the first of them. A nonempty string, list or
     * object without storage is copied as empty and an unknown kind as null;
     * values from a config::Document never have either.
     */
    static ParamTree from_params(const Params& value) {
      ParamTree result;
      switch (value.kind) {
        case ParamKind::null:
          break;
        case ParamKind::boolean:
          result = ParamTree(value.value.boolean);
          break;
        case ParamKind::integer:
          result = ParamTree(value.value.integer);
          break;
        case ParamKind::real:
          result = ParamTree(value.value.real);
          break;
        case ParamKind::string:
          result = ParamTree(text_of(value.value.string));
          break;
        case ParamKind::list:
          result = list();
          if (value.value.list.data) {
            result.items_.reserve(value.value.list.size);
            for (std::size_t index = 0; index < value.value.list.size; ++index)
              result.items_.push_back(from_params(value.value.list.data[index]));
          }
          break;
        case ParamKind::object:
          result = object();
          if (value.value.object.data) {
            result.entries_.reserve(value.value.object.size);
            for (std::size_t index = 0; index < value.value.object.size; ++index) {
              const ParamEntry& entry = value.value.object.data[index];
              result.entries_.emplace_back(std::string(text_of(entry.name)),
                                           from_params(entry.value));
            }
          }
          break;
      }
      return result;
    }

    /** The kind of value held; an object is an ordered map. */
    ParamKind kind() const noexcept { return kind_; }

    /// @{
    /** The held scalar, or false, 0, 0.0 or empty text when the kind differs. */
    bool boolean() const noexcept { return kind_ == ParamKind::boolean && boolean_; }
    std::int64_t integer() const noexcept { return kind_ == ParamKind::integer ? integer_ : 0; }
    double real() const noexcept { return kind_ == ParamKind::real ? real_ : 0.0; }
    std::string_view string() const noexcept {
      return kind_ == ParamKind::string ? std::string_view(string_) : std::string_view();
    }
    /// @}

    /** Number of list items or object entries; 0 for a scalar or null. */
    std::size_t size() const noexcept {
      return kind_ == ParamKind::list     ? items_.size()
             : kind_ == ParamKind::object ? entries_.size()
                                          : 0;
    }

    /** List items in order; empty unless this is a list. */
    const std::vector<ParamTree>& items() const noexcept { return items_; }

    /** Object entries in insertion order; empty unless this is an object. */
    const std::vector<std::pair<std::string, ParamTree>>& entries() const noexcept {
      return entries_;
    }

    /**
     * Inserts `value` under `key`, or replaces the value of an existing `key`
     * in place, keeping its position. A non-object first becomes an empty
     * object. Returns *this.
     */
    ParamTree& set(std::string_view key, ParamTree value) & {
      // Copy the key first: it may point into a value that the conversion below discards.
      std::string name(key);
      if (kind_ != ParamKind::object) *this = object();
      for (std::pair<std::string, ParamTree>& entry : entries_)
        if (entry.first == name) {
          entry.second = std::move(value);
          return *this;
        }
      entries_.emplace_back(std::move(name), std::move(value));
      return *this;
    }

    /** As set on a named tree, for a temporary: returns the tree itself, moved. */
    ParamTree set(std::string_view key, ParamTree value) && {
      static_cast<ParamTree&>(*this).set(key, std::move(value));
      return std::move(*this);
    }

    /** Appends `value`. A non-list first becomes an empty list. Returns *this. */
    ParamTree& push(ParamTree value) & {
      if (kind_ != ParamKind::list) *this = list();
      items_.push_back(std::move(value));
      return *this;
    }

    /** As push on a named tree, for a temporary: returns the tree itself, moved. */
    ParamTree push(ParamTree value) && {
      static_cast<ParamTree&>(*this).push(std::move(value));
      return std::move(*this);
    }

    /// @{
    /**
     * The value under the first entry named `key`, or null when absent or when
     * this is not an object. The pointer is valid until this tree is next
     * modified or destroyed. Through the non-const overload, changing the
     * value modifies this tree.
     */
    const ParamTree* find(std::string_view key) const noexcept {
      if (kind_ != ParamKind::object) return nullptr;
      for (const std::pair<std::string, ParamTree>& entry : entries_)
        if (entry.first == key) return &entry.second;
      return nullptr;
    }
    ParamTree* find(std::string_view key) noexcept {
      return const_cast<ParamTree*>(static_cast<const ParamTree&>(*this).find(key));
    }
    /// @}

    /**
     * Borrowed view of the whole tree, with object entries in insertion
     * order, for the config API (config::copy_params, normalize_params,
     * validate_params). The view and every pointer in it stay valid until
     * this tree or any value in it is next modified, moved from or destroyed.
     * Calling view() again without a modification leaves earlier views valid.
     * view() writes index arrays stored inside the tree, so, like a
     * modification, it must not run concurrently with any other use of the
     * same tree (see the class comment).
     */
    Params view() const {
      Params result{};
      result.kind = kind_;
      switch (kind_) {
        case ParamKind::null:
          break;
        case ParamKind::boolean:
          result.value.boolean = boolean_;
          break;
        case ParamKind::integer:
          result.value.integer = integer_;
          break;
        case ParamKind::real:
          result.value.real = real_;
          break;
        case ParamKind::string:
          result.value.string = {string_.data(), string_.size()};
          break;
        case ParamKind::list:
          // Same size as before means no reallocation, so earlier views stay valid.
          item_views_.resize(items_.size());
          for (std::size_t index = 0; index < items_.size(); ++index)
            item_views_[index] = items_[index].view();
          result.value.list = {item_views_.data(), item_views_.size()};
          break;
        case ParamKind::object:
          entry_views_.resize(entries_.size());
          for (std::size_t index = 0; index < entries_.size(); ++index)
            entry_views_[index] = {{entries_[index].first.data(), entries_[index].first.size()},
                                   entries_[index].second.view()};
          result.value.object = {entry_views_.data(), entry_views_.size()};
          break;
      }
      return result;
    }

    /** Exchanges the contents of two trees. */
    void swap(ParamTree& other) noexcept {
      using std::swap;
      swap(kind_, other.kind_);
      swap(boolean_, other.boolean_);
      swap(integer_, other.integer_);
      swap(real_, other.real_);
      swap(string_, other.string_);
      swap(items_, other.items_);
      swap(entries_, other.entries_);
      swap(item_views_, other.item_views_);
      swap(entry_views_, other.entry_views_);
    }

   private:
    static std::string_view text_of(ParamString text) noexcept {
      return text.data ? std::string_view(text.data, text.size) : std::string_view();
    }

    ParamKind kind_ = ParamKind::null;
    bool boolean_ = false;
    std::int64_t integer_ = 0;
    double real_ = 0;
    std::string string_;
    std::vector<ParamTree> items_;
    std::vector<std::pair<std::string, ParamTree>> entries_;
    // Arrays that view() fills; they hold no state of their own.
    mutable std::vector<Params> item_views_;
    mutable std::vector<ParamEntry> entry_views_;
  };
}  // namespace curf
