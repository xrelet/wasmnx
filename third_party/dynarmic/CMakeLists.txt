cmake_minimum_required(VERSION 3.16)

# Bundled fmt, mcl, robin-map (no system deps, works identically on native & Emscripten)
set(FMT_INSTALL OFF CACHE BOOL "" FORCE)
set(FMT_DOC OFF CACHE BOOL "" FORCE)
set(FMT_TEST OFF CACHE BOOL "" FORCE)
add_subdirectory(externals/fmt EXCLUDE_FROM_ALL)
target_compile_definitions(fmt PUBLIC FMT_CONSTEVAL=)
target_compile_options(fmt PUBLIC -Wno-deprecated-literal-operator)

set(MCL_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(externals/mcl EXCLUDE_FROM_ALL)

add_library(tsl_robin_map INTERFACE)
target_include_directories(tsl_robin_map INTERFACE externals/robin-map/include)

add_library(dynarmic_a64_ir STATIC
    src/dynarmic/common/crypto/aes.cpp
    src/dynarmic/common/crypto/crc32.cpp
    src/dynarmic/common/crypto/sm4.cpp
    src/dynarmic/common/fp/fused.cpp
    src/dynarmic/common/fp/op/FPCompare.cpp
    src/dynarmic/common/fp/op/FPConvert.cpp
    src/dynarmic/common/fp/op/FPMulAdd.cpp
    src/dynarmic/common/fp/op/FPRecipEstimate.cpp
    src/dynarmic/common/fp/op/FPRecipExponent.cpp
    src/dynarmic/common/fp/op/FPRecipStepFused.cpp
    src/dynarmic/common/fp/op/FPRoundInt.cpp
    src/dynarmic/common/fp/op/FPRSqrtEstimate.cpp
    src/dynarmic/common/fp/op/FPRSqrtStepFused.cpp
    src/dynarmic/common/fp/op/FPToFixed.cpp
    src/dynarmic/common/fp/process_exception.cpp
    src/dynarmic/common/fp/process_nan.cpp
    src/dynarmic/common/fp/unpacked.cpp
    src/dynarmic/common/math_util.cpp
    src/dynarmic/common/memory_pool.cpp
    src/dynarmic/common/u128.cpp
    src/dynarmic/frontend/A32/a32_types.cpp
    src/dynarmic/frontend/A64/a64_ir_emitter.cpp
    src/dynarmic/frontend/A64/a64_location_descriptor.cpp
    src/dynarmic/frontend/A64/a64_types.cpp
    src/dynarmic/frontend/A64/translate/a64_translate.cpp
    src/dynarmic/frontend/A64/translate/impl/a64_branch.cpp
    src/dynarmic/frontend/A64/translate/impl/a64_exception_generating.cpp
    src/dynarmic/frontend/A64/translate/impl/data_processing_addsub.cpp
    src/dynarmic/frontend/A64/translate/impl/data_processing_bitfield.cpp
    src/dynarmic/frontend/A64/translate/impl/data_processing_conditional_compare.cpp
    src/dynarmic/frontend/A64/translate/impl/data_processing_conditional_select.cpp
    src/dynarmic/frontend/A64/translate/impl/data_processing_crc32.cpp
    src/dynarmic/frontend/A64/translate/impl/data_processing_logical.cpp
    src/dynarmic/frontend/A64/translate/impl/data_processing_multiply.cpp
    src/dynarmic/frontend/A64/translate/impl/data_processing_pcrel.cpp
    src/dynarmic/frontend/A64/translate/impl/data_processing_register.cpp
    src/dynarmic/frontend/A64/translate/impl/data_processing_shift.cpp
    src/dynarmic/frontend/A64/translate/impl/floating_point_compare.cpp
    src/dynarmic/frontend/A64/translate/impl/floating_point_conditional_compare.cpp
    src/dynarmic/frontend/A64/translate/impl/floating_point_conditional_select.cpp
    src/dynarmic/frontend/A64/translate/impl/floating_point_conversion_fixed_point.cpp
    src/dynarmic/frontend/A64/translate/impl/floating_point_conversion_integer.cpp
    src/dynarmic/frontend/A64/translate/impl/floating_point_data_processing_one_register.cpp
    src/dynarmic/frontend/A64/translate/impl/floating_point_data_processing_three_register.cpp
    src/dynarmic/frontend/A64/translate/impl/floating_point_data_processing_two_register.cpp
    src/dynarmic/frontend/A64/translate/impl/impl.cpp
    src/dynarmic/frontend/A64/translate/impl/load_store_exclusive.cpp
    src/dynarmic/frontend/A64/translate/impl/load_store_load_literal.cpp
    src/dynarmic/frontend/A64/translate/impl/load_store_multiple_structures.cpp
    src/dynarmic/frontend/A64/translate/impl/load_store_no_allocate_pair.cpp
    src/dynarmic/frontend/A64/translate/impl/load_store_register_immediate.cpp
    src/dynarmic/frontend/A64/translate/impl/load_store_register_pair.cpp
    src/dynarmic/frontend/A64/translate/impl/load_store_register_register_offset.cpp
    src/dynarmic/frontend/A64/translate/impl/load_store_register_unprivileged.cpp
    src/dynarmic/frontend/A64/translate/impl/load_store_single_structure.cpp
    src/dynarmic/frontend/A64/translate/impl/move_wide.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_across_lanes.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_aes.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_copy.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_crypto_four_register.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_crypto_three_register.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_extract.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_modified_immediate.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_permute.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_scalar_pairwise.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_scalar_shift_by_immediate.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_scalar_three_same.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_scalar_two_register_misc.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_scalar_x_indexed_element.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_sha.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_sha512.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_shift_by_immediate.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_table_lookup.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_three_different.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_three_same.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_three_same_extra.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_two_register_misc.cpp
    src/dynarmic/frontend/A64/translate/impl/simd_vector_x_indexed_element.cpp
    src/dynarmic/frontend/A64/translate/impl/sys_dc.cpp
    src/dynarmic/frontend/A64/translate/impl/sys_ic.cpp
    src/dynarmic/frontend/A64/translate/impl/system.cpp
    src/dynarmic/frontend/A64/translate/impl/system_flag_format.cpp
    src/dynarmic/frontend/A64/translate/impl/system_flag_manipulation.cpp
    src/dynarmic/frontend/imm.cpp
    src/dynarmic/ir/basic_block.cpp
    src/dynarmic/ir/ir_emitter.cpp
    src/dynarmic/ir/location_descriptor.cpp
    src/dynarmic/ir/microinstruction.cpp
    src/dynarmic/ir/opcodes.cpp
    src/dynarmic/ir/opt/a64_callback_config_pass.cpp
    src/dynarmic/ir/opt/a64_get_set_elimination_pass.cpp
    src/dynarmic/ir/opt/a64_merge_interpret_blocks.cpp
    src/dynarmic/ir/opt/constant_propagation_pass.cpp
    src/dynarmic/ir/opt/dead_code_elimination_pass.cpp
    src/dynarmic/ir/opt/identity_removal_pass.cpp
    src/dynarmic/ir/opt/naming_pass.cpp
    src/dynarmic/ir/opt/polyfill_pass.cpp
    src/dynarmic/ir/opt/verification_pass.cpp
    src/dynarmic/ir/type.cpp
    src/dynarmic/ir/value.cpp
)

target_compile_features(dynarmic_a64_ir PUBLIC cxx_std_20)
target_include_directories(dynarmic_a64_ir PUBLIC src)
target_link_libraries(dynarmic_a64_ir PUBLIC fmt::fmt merry::mcl tsl_robin_map)
target_compile_options(dynarmic_a64_ir PRIVATE
    -fbracket-depth=1024
    -Wno-missing-braces
    -Wno-unused-parameter
    -Wno-sign-compare
)
