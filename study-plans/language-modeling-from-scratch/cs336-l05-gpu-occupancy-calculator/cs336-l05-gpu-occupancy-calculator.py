def gpu_occupancy(
    threads_per_block: int,
    registers_per_thread: int,
    shared_mem_per_block: int,
    max_threads_per_sm: int,
    max_warps_per_sm: int,
    max_blocks_per_sm: int,
    max_registers_per_sm: int,
    max_shared_mem_per_sm: int,
    warp_size: int = 32,
) -> dict[str, int | float]:
    # 1. Warps per block: ceiling(threads_per_block / warp_size)
    warps_per_block = (threads_per_block + warp_size - 1) // warp_size

    # Handle invalid/empty block edge cases
    if warps_per_block <= 0 or max_warps_per_sm <= 0:
        return {"blocks_per_sm": 0, "resident_warps": 0, "occupancy": 0.0}

    # 2. Effective threads and registers consumed per block
    effective_threads_per_block = warps_per_block * warp_size
    registers_per_block = registers_per_thread * effective_threads_per_block

    # 3. Compute maximum blocks allowed under each of the 5 SM limits
    limits = [
        max_blocks_per_sm,
        max_warps_per_sm // warps_per_block,
        max_threads_per_sm // effective_threads_per_block,
    ]

    if registers_per_block > 0:
        limits.append(max_registers_per_sm // registers_per_block)

    if shared_mem_per_block > 0:
        limits.append(max_shared_mem_per_sm // shared_mem_per_block)

    # 4. Bottleneck resource determines resident blocks
    blocks_per_sm = max(0, min(limits))
    resident_warps = blocks_per_sm * warps_per_block
    occupancy = float(resident_warps / max_warps_per_sm)

    return {
        "blocks_per_sm": int(blocks_per_sm),
        "resident_warps": int(resident_warps),
        "occupancy": occupancy,
    }
