/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <memory>
#include <utility>
#include <variant>
#include <mcl/stdint.hpp>

#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::IR {
namespace Term {

template<typename T>
class RecursiveWrapper {
public:
    RecursiveWrapper() : ptr_(std::make_unique<T>()) {}
    RecursiveWrapper(const T& v) : ptr_(std::make_unique<T>(v)) {}
    RecursiveWrapper(T&& v) : ptr_(std::make_unique<T>(std::move(v))) {}
    RecursiveWrapper(const RecursiveWrapper& o) : ptr_(std::make_unique<T>(*o.ptr_)) {}
    RecursiveWrapper(RecursiveWrapper&&) noexcept = default;
    RecursiveWrapper& operator=(const RecursiveWrapper& o) {
        if (this != &o) *ptr_ = *o.ptr_;
        return *this;
    }
    RecursiveWrapper& operator=(RecursiveWrapper&&) noexcept = default;
    RecursiveWrapper& operator=(const T& v) { *ptr_ = v; return *this; }
    RecursiveWrapper& operator=(T&& v) { *ptr_ = std::move(v); return *this; }

    T& get() { return *ptr_; }
    const T& get() const { return *ptr_; }
    T& operator*() { return *ptr_; }
    const T& operator*() const { return *ptr_; }
    T* operator->() { return ptr_.get(); }
    const T* operator->() const { return ptr_.get(); }
    operator T&() { return *ptr_; }
    operator const T&() const { return *ptr_; }

private:
    std::unique_ptr<T> ptr_;
};

struct Invalid {};

/**
 * This terminal instruction calls the interpreter, starting at `next`.
 * The interpreter must interpret exactly `num_instructions` instructions.
 */
struct Interpret {
    explicit Interpret(const LocationDescriptor& next_)
            : next(next_) {}
    LocationDescriptor next;  ///< Location at which interpretation starts.
    size_t num_instructions = 1;
};

/**
 * This terminal instruction returns control to the dispatcher.
 * The dispatcher will use the current cpu state to determine what comes next.
 */
struct ReturnToDispatch {};

/**
 * This terminal instruction jumps to the basic block described by `next` if we have enough
 * cycles remaining. If we do not have enough cycles remaining, we return to the
 * dispatcher, which will return control to the host.
 */
struct LinkBlock {
    explicit LinkBlock(const LocationDescriptor& next_)
            : next(next_) {}
    LocationDescriptor next;  ///< Location descriptor for next block.
};

/**
 * This terminal instruction jumps to the basic block described by `next` unconditionally.
 * This is an optimization and MUST only be emitted when this is guaranteed not to result
 * in hanging, even in the face of other optimizations. (In practice, this means that only
 * forward jumps to short-ish blocks would use this instruction.)
 * A backend that doesn't support this optimization may choose to implement this exactly
 * as LinkBlock.
 */
struct LinkBlockFast {
    explicit LinkBlockFast(const LocationDescriptor& next_)
            : next(next_) {}
    LocationDescriptor next;  ///< Location descriptor for next block.
};

/**
 * This terminal instruction checks the top of the Return Stack Buffer against the current
 * location descriptor. If RSB lookup fails, control is returned to the dispatcher.
 * This is an optimization for faster function calls. A backend that doesn't support
 * this optimization or doesn't have a RSB may choose to implement this exactly as
 * ReturnToDispatch.
 */
struct PopRSBHint {};

/**
 * This terminal instruction performs a lookup of the current location descriptor in the
 * fast dispatch lookup table. A backend that doesn't support this optimization may choose
 * to implement this exactly as ReturnToDispatch.
 */
struct FastDispatchHint {};

struct If;
struct CheckBit;
struct CheckHalt;
/// A Terminal is the terminal instruction in a MicroBlock.
using Terminal = std::variant<
    Invalid,
    Interpret,
    ReturnToDispatch,
    LinkBlock,
    LinkBlockFast,
    PopRSBHint,
    FastDispatchHint,
    RecursiveWrapper<If>,
    RecursiveWrapper<CheckBit>,
    RecursiveWrapper<CheckHalt>>;

/**
 * This terminal instruction conditionally executes one terminal or another depending
 * on the run-time state of the ARM flags.
 */
struct If {
    If(Cond if_, Terminal then_, Terminal else_)
            : if_(if_), then_(std::move(then_)), else_(std::move(else_)) {}
    Cond if_;
    Terminal then_;
    Terminal else_;
};

/**
 * This terminal instruction conditionally executes one terminal or another depending
 * on the run-time state of the check bit.
 * then_ is executed if the check bit is non-zero, otherwise else_ is executed.
 */
struct CheckBit {
    CheckBit(Terminal then_, Terminal else_)
            : then_(std::move(then_)), else_(std::move(else_)) {}
    Terminal then_;
    Terminal else_;
};

/**
 * This terminal instruction checks if a halt was requested. If it wasn't, else_ is
 * executed.
 */
struct CheckHalt {
    explicit CheckHalt(Terminal else_)
            : else_(std::move(else_)) {}
    Terminal else_;
};

}  // namespace Term

using Term::Terminal;

}  // namespace Dynarmic::IR
