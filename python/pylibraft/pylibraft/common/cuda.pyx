#
# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0
#

# cython: profile=False
# distutils: language = c++
# cython: embedsignature = True
# cython: language_level = 3

from cuda.bindings.cyruntime cimport (
    cudaError_t,
    cudaGetErrorName,
    cudaGetErrorString,
    cudaGetLastError,
    cudaSuccess,
)


class CudaRuntimeError(RuntimeError):
    def __init__(self, extraMsg=None):
        cdef cudaError_t e = cudaGetLastError()
        cdef str errMsg = cudaGetErrorString(e).decode()
        cdef str errName = cudaGetErrorName(e).decode()
        msg = "Error! %s reason='%s'" % (errName, errMsg)
        if extraMsg is not None:
            msg += " extraMsg='%s'" % extraMsg
        super(CudaRuntimeError, self).__init__(msg)
