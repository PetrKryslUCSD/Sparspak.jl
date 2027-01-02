module SparspakIntervalArithmeticExt

using IntervalArithmetic: Interval, isequal_interval, isthinzero
import Sparspak.GenericBlasLapackFragments: _iszero, _isone

_iszero(x::Union{Interval, Complex{<:Interval}}) = isthinzero(x)
_isone(x::Union{Interval, Complex{<:Interval}}) = isequal_interval(x, one(x))

end
