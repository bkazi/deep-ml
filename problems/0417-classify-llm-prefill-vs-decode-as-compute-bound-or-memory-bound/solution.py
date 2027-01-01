def classify_llm_phases(num_params: int, sequence_length: int, batch_size: int, bytes_per_param: int, peak_flops: float, peak_bandwidth: float) -> dict:
    """
    Analyze prefill and decode phases of LLM inference using the Roofline Model.

    Args:
        num_params: Total number of model parameters
        sequence_length: Number of input tokens processed during prefill
        batch_size: Number of sequences processed in parallel during decode
        bytes_per_param: Memory footprint per parameter (e.g., 2 for FP16)
        peak_flops: Hardware peak compute throughput (FLOP/s)
        peak_bandwidth: Hardware peak memory bandwidth (bytes/s)

    Returns:
        Dictionary containing ridge_point and analysis dicts for 'prefill' and 'decode',
        each with total_flops, memory_bytes, arithmetic_intensity, bottleneck,
        achieved_flops, and utilization_percent.
    """

    ridge_point = peak_flops / peak_bandwidth

    prefill_flops = 2 * num_params * sequence_length
    prefill_bandwidth = num_params * bytes_per_param
    prefill_intensity = prefill_flops / prefill_bandwidth
    prefill_bottlneck = 'compute-bound' if prefill_intensity >= ridge_point else 'memory-bound'
    prefill_achieved = min(prefill_intensity, ridge_point) * min(peak_bandwidth, prefill_bandwidth)
    prefill_util = prefill_achieved / peak_flops

    decode_flops = 2 * num_params * batch_size
    decode_bandwidth = num_params * bytes_per_param
    decode_intensity = decode_flops / decode_bandwidth
    decode_bottlneck = 'compute-bound' if decode_intensity > ridge_point else 'memory-bound'
    decode_achieved = min(decode_intensity, ridge_point) * min(peak_bandwidth, decode_bandwidth)
    decode_util = decode_achieved / peak_flops


    return {
        'ridge_point': ridge_point,
        'prefill': {
            'total_flops': prefill_flops,
            'memory_bytes': prefill_bandwidth,
            'arithmetic_intensity': prefill_intensity,
            'bottleneck': prefill_bottlneck,
            'achieved_flops': prefill_achieved,
            'utilization_percent': prefill_util * 100.0
        },
        'decode': {
            'total_flops': decode_flops,
            'memory_bytes': decode_bandwidth,
            'arithmetic_intensity': decode_intensity,
            'bottleneck': decode_bottlneck,
            'achieved_flops': decode_achieved,
            'utilization_percent': decode_util * 100.0
        }
    }