"""
    FixRefBus(form, reference_indices)

Example-specific bound map: apply SigmoidBoundMap, then set reference-angle
rows to zero. Construct the mask on the formulation's device. Zero must lie
in each reference variable's bounds. This is an architectural restriction in
addition to the paper's output-bound map.
"""
struct FixRefBus{V<:AbstractVector} <: AbstractBoundMap
    mask::V
end

function FixRefBus(form::ALMFormulation, reference_indices)
    lower, upper = Array(form.xlower), Array(form.xupper)
    mask = ones(eltype(lower), length(lower))
    for i in reference_indices
        lower[i] <= 0 <= upper[i] ||
            throw(ArgumentError("reference angle zero must lie inside its bounds"))
        mask[i] = 0
    end
    device_mask = similar(form.xlower)
    copyto!(device_mask, mask)
    return FixRefBus(device_mask)
end

L2OALM.enforces_bounds(::FixRefBus) = true
L2OALM.map_primal(b::FixRefBus, form::ALMFormulation, Z::AbstractMatrix) =
    map_primal(SigmoidBoundMap(), form, Z) .* b.mask
