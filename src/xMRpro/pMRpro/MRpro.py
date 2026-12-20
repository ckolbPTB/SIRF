'''
Interface to MRpro
'''

# SyneRBI Synergistic Image Reconstruction Framework (SIRF)
# Copyright 2026 Physikalisch-Technische Bundesanstalt (PTB)
#
# This is software developed for the Collaborative Computational
# Project in Synergistic Reconstruction for Biomedical Imaging (formerly CCP PETMR)
# (http://www.ccpsynerbi.ac.uk/).
#
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#       http://www.apache.org/licenses/LICENSE-2.0
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
import numpy
import mrpro 
import dataclasses
import operator
import torch

from sirf import SIRF
from sirf.SIRF import ArrayContainer, DataContainer
from sirf.Utilities import (
    HANDLE,
    RE_PYEXT,
    Handle,
    assert_validity,
    cpp_int_dtype,
    error,
    examples_data_path,
    existing_filepath,
    label_and_name,
    name_and_parameters,
    parse_arglist,
    pTest,
    show_2D_array,
    show_3D_array,
)

class _Handle:
    valid = True
    
_HANDLE = _Handle()

_SCALARS = (int, float, complex, torch.Tensor)


def _like(b, a):
    '''Converts a scalar or array b to a tensor with the dtype and device of a.'''
    return torch.as_tensor(b, dtype=a.dtype, device=a.device)


# element-wise operations with two operands: name -> f(tensor, operand), generated as method(self, other, out=None)
_BINARY = {
    'add': operator.add,
    'subtract': operator.sub,
    'multiply': operator.mul,
    'divide': operator.truediv,
    'power': torch.pow,
    'maximum': lambda a, b: torch.maximum(a, _like(b, a)),
    'minimum': lambda a, b: torch.minimum(a, _like(b, a)),
}

# element-wise operations with one operand: name -> f(tensor), generated as method(self, out=None)
_UNARY = {
    'abs': torch.abs,
    'sqrt': torch.sqrt,
    'exp': torch.exp,
    'log': torch.log,
    'sign': torch.sgn,
}

# reductions to a Python number: name -> f(tensor), generated as method(self)
_REDUCTIONS = {
    'sum': torch.sum,
    'min': torch.min,
    'max': torch.max,
    'mean': torch.mean,
}


def _binary_method(name, fn):
    def method(self, other, out=None, *args, **kwargs):
        return self._result(fn(self._tensor(), self._operand(other)), out)

    method.__name__ = name
    method.__doc__ = f'Element-wise {name} with a container, tensor or scalar; written into `out` if given.'
    return method


def _unary_method(name, fn):
    def method(self, out=None, *args, **kwargs):
        return self._result(fn(self._tensor()), out)

    method.__name__ = name
    method.__doc__ = f'Element-wise {name}; written into `out` if given.'
    return method


def _reduction_method(name, fn):
    def method(self, *args, **kwargs):
        return fn(self._tensor()).item()

    method.__name__ = name
    method.__doc__ = f'Returns the {name} of all data values as a Python number.'
    return method


class TensorArithmetic:
    '''Mixin implementing the CIL / SIRF DataContainer interface on a torch tensor.'''

    # --- hooks to be provided by the subclass -------------------------------
    def _tensor(self):
        '''Returns the torch tensor holding the data.'''
        raise NotImplementedError

    def _new_with(self, tensor):
        '''Returns a new container of the same type, with the same metadata and the given data.'''
        raise NotImplementedError

    # --- helpers --------------------------------------------------------------
    def _operand(self, x):
        '''Returns the tensor of a container, or x itself for scalars and tensors.'''
        return x._tensor() if isinstance(x, TensorArithmetic) else x

    def _result(self, value, out):
        '''Returns a new container with the data `value`, or writes it into `out` (as CIL expects).'''
        if out is None:
            return self._new_with(value)
        out._tensor().copy_(value)
        return out

    def _binary(self, other, op, reflected=False):
        if not isinstance(other, (TensorArithmetic, *_SCALARS)):
            return NotImplemented
        a, b = self._tensor(), self._operand(other)
        return self._new_with(op(b, a) if reflected else op(a, b))

    # --- Python operators (CIL uses x + y, 2 * x, x / y, abs(x), x ** 2, ...) ---
    def __add__(self, other):      return self._binary(other, operator.add)
    def __radd__(self, other):     return self._binary(other, operator.add, reflected=True)
    def __sub__(self, other):      return self._binary(other, operator.sub)
    def __rsub__(self, other):     return self._binary(other, operator.sub, reflected=True)
    def __mul__(self, other):      return self._binary(other, operator.mul)
    def __rmul__(self, other):     return self._binary(other, operator.mul, reflected=True)
    def __truediv__(self, other):  return self._binary(other, operator.truediv)
    def __rtruediv__(self, other): return self._binary(other, operator.truediv, reflected=True)
    def __pow__(self, other):      return self._binary(other, torch.pow)
    def __neg__(self):             return self._new_with(-self._tensor())
    def __abs__(self):             return self.abs()

    def __iadd__(self, other):
        self._tensor().add_(self._operand(other))
        return self

    def __isub__(self, other):
        self._tensor().sub_(self._operand(other))
        return self

    def __imul__(self, other):
        self._tensor().mul_(self._operand(other))
        return self

    def __itruediv__(self, other):
        self._tensor().div_(self._operand(other))
        return self

    # --- operations that are not simple table entries -------------------------
    def sapyb(self, a, y, b, out=None, num_threads=None):
        '''Returns a * self + b * y, where a and b are scalars or containers.'''
        value = self._operand(a) * self._tensor() + self._operand(b) * self._operand(y)
        return self._result(value, out)

    def axpby(self, a, b, y, out=None, **kwargs):
        '''Returns a * self + b * y (argument order of SIRF's axpby).'''
        return self.sapyb(a, y, b, out=out)

    def dot(self, other):
        '''Dot product of the data viewed as vectors, sum(conj(other) * self) as in SIRF's data views.'''
        return torch.vdot(self._operand(other).flatten(), self._tensor().flatten()).item()

    def norm(self, *args, **kwargs):
        return torch.linalg.vector_norm(self._tensor()).item()

    def squared_norm(self):
        return self.norm() ** 2

    # --- copying and filling --------------------------------------------------
    def clone(self):
        '''Returns a copy with its own data; header and trajectory are shared.'''
        return self._new_with(self._tensor().clone())

    def copy(self):
        '''alias of clone'''
        return self.clone()

    def fill(self, value):
        '''Fills the data with a number, a tensor/array of the same shape, or another container.'''
        t = self._tensor()
        if isinstance(value, TensorArithmetic):
            t.copy_(value._tensor())
        elif isinstance(value, torch.Tensor):
            t.copy_(value)
        elif isinstance(value, (int, float, complex)):
            t.fill_(value)
        else:
            t.copy_(torch.as_tensor(value, dtype=t.dtype, device=t.device))
        return self

    def allocate(self, value=0, **kwargs):
        '''Returns a new container like self, filled with value.'''
        return self.clone().fill(value)

    # --- properties and NumPy access --------------------------------------------
    @property
    def shape(self):
        return tuple(self._tensor().shape)

    @property
    def dtype(self):
        return self._tensor().dtype

    @property
    def size(self):
        return self._tensor().numel()

    def as_array(self):
        return self._tensor().detach().cpu().numpy()

    def __array__(self, dtype=None, copy=None):
        arr = self.as_array()
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        if copy:
            arr = arr.copy()
        return arr


# generate the table-driven methods
for _name, _fn in _BINARY.items():
    setattr(TensorArithmetic, _name, _binary_method(_name, _fn))
for _name, _fn in _UNARY.items():
    setattr(TensorArithmetic, _name, _unary_method(_name, _fn))
for _name, _fn in _REDUCTIONS.items():
    setattr(TensorArithmetic, _name, _reduction_method(_name, _fn))
del _name, _fn


class AcquisitionData(TensorArithmetic):
    '''
    Class for an MR acquisitions container.
    '''
    #def __init__(self, file=None, all_=True, ignored=IgnoreMask(0)):
    def __init__(self, file=None):
        self._kdata = None
        self.sorted = True
        self.info = None
        if file is not None:
            try:
                self._kdata = mrpro.data.KData.from_file(file, mrpro.data.traj_calculators.KTrajectoryIsmrmrd(normalize=True))
            except:
                self._kdata = mrpro.data.KData.from_file(file, mrpro.data.traj_calculators.KTrajectoryCartesian())

    @property
    def handle(self):
        return None if self._kdata is None else _HANDLE
    
    def _tensor(self):
        return self._kdata.data

    def _new_with(self, tensor):
        return self._wrap(dataclasses.replace(self._kdata, data=tensor))
    
    def _wrap(self, kdata):
        """Create a new AcquisitionData around a KData object."""
        out = AcquisitionData()      
        out._kdata = kdata
        out.sorted = self.sorted
        out.info = self.info
        return out

    @staticmethod
    def set_storage_scheme(scheme):
        '''Sets acquisition data storage scheme.'''
        if scheme != 'memory':
            msg = 'WARNING: storage scheme ' + repr(scheme) + ' not supported,'
            msg += ' using memory storage scheme instead'
            print(msg)

    @staticmethod
    def get_storage_scheme():
        '''Returns acquisition data storage scheme.
        '''
        return 'memory'

    def dimensions(self):
        '''
        Returns acquisitions dimensions as a tuple (*nother, nc, nk2, nk1, nk0), where nk0
        is the number of sampling points along the readout, nk1 is the number of points along
        the first phase encoding direction and nk2 is the number of points along the 
        second phase encoding direction. nc is the number of coils and nother can be different
        dimensions such as number of slices or number of averages.
        '''
        return tuple(self._kdata.shape)
    
    def cuda(self):
        self._kdata.cuda()
        
    def cpu(self):
        self._kdata.cpu()


DataContainer.register(AcquisitionData)


class ImageData(TensorArithmetic):
    '''
    Class for an MR images container.
    Each item in the container is a 3D complex or float array of the image
    values on an xyz-slice (z-dimension is normally 1).
    '''
    def __init__(self, file=None):
        if file is None:
            return
        self._idata = mrpro.data.IData.from_file(file)
        
    @property
    def handle(self):
        return None if self._idata is None else _HANDLE
    
    def _tensor(self):
        return self._idata.data

    def _new_with(self, tensor):
        return self._wrap(dataclasses.replace(self._idata, data=tensor))
    
    def _wrap(self, idata):
            """Create a new AcquisitionData around a KData object."""
            out = ImageData()      
            out._idata = idata
            return out
    
    def same_object(self):
        return ImageData()

    def real_abs(self, out=None):
        ''' WARNING: this method produces images of type different from that
            of self.
        '''
        if out is None:
            images = ImageData()
        else:
            images = out
        images._idata = self._idata.abs().real
        if out is None:
            return images

    def real(self):
        ''' WARNING: this method produces images of type different from that
            of self.
        '''
        images = ImageData()
        images._idata = self._idata.real
        return images
    
    def clone(self):
            id = ImageData()
            id._idata = self._idata.clone()
            return id
    
    def copy(self):
        '''alias of clone'''
        return self.clone()
    
    def cuda(self):
        self._idata.cuda()
        
    def cpu(self):
        self._idata.cpu()


SIRF.ImageData.register(ImageData)


def _check_data(obj, cls, name):
    '''Raises if obj is not an initialised instance of cls.'''
    if not isinstance(obj, cls) or obj.handle is None:
        raise ValueError(f'{name} must be an initialised {cls.__name__}, got {type(obj).__name__}.')


def _assign_kdata(out, tmp):
    '''Writes tmp into out (in place if out already holds data), as CIL expects for the `out` argument.'''
    if out.handle is None:
        out.handle = tmp.handle
    else:
        out._kdata.data.copy_(tmp._kdata.data)
        
def _assign_idata(out, tmp):
    '''Writes tmp into out (in place if out already holds data), as CIL expects for the `out` argument.'''
    if out.handle is None:
        out.handle = tmp.handle
    else:
        out._idata.data.copy_(tmp._idata.data)


class AcquisitionModel:
    '''
    Class for MR acquisition model, an operator that maps images into
    simulated acquisitions.
    '''
    def __init__(self, acqs=None, imgs=None):
        '''
        acqs: AcquisitionData, used as the template for the acquisition space
        imgs: ImageData, optional template for the image space; if omitted, the image shape is
              derived from acqs
        '''
        self.handle = None
        self.fourier_op = None
        self.csm_op = None
        self.dcf_op = None
        self.range_shape = None
        self.domain_shape = None
        self.acqs_header = None
        self.acqs_traj = None
        self._dtype = torch.complex64
        self._device = torch.device('cpu')
        if acqs is not None:
            self.set_up(acqs, imgs)

    def set_up(self, acqs, imgs=None):
        '''
        Builds the operators from the acquisition data.
        acqs: AcquisitionData
        imgs: ImageData (optional)
        '''
        _check_data(acqs, AcquisitionData, 'acqs')
        if imgs is not None:
            _check_data(imgs, ImageData, 'imgs')

        direct_recon = mrpro.algorithms.reconstruction.DirectReconstruction(acqs._kdata)
        self.fourier_op = direct_recon.fourier_op
        self.csm_op = direct_recon.csm_op
        self.dcf_op = direct_recon.dcf_op
        self._build_operator()

        self._dtype = acqs._kdata.data.dtype
        self._device = acqs._kdata.data.device
        self.range_shape = tuple(acqs._kdata.data.shape)
        if imgs is not None:
            self.domain_shape = tuple(imgs._kdata.data.shape)
        else:
            # one adjoint call is much cheaper than a full reconstruction just to get the shape
            with torch.no_grad():
                self.domain_shape = tuple(self.handle.H(acqs._kdata.data)[0].shape)
        self.acqs_header = acqs._kdata.header.clone()
        self.acqs_traj = acqs._kdata.traj.clone()

    def _build_operator(self):
        '''Combines the Fourier operator with the coil sensitivity operator (if any).'''
        if self.csm_op is None:
            self.handle = self.fourier_op
        else:
            self.handle = self.fourier_op @ self.csm_op

    def set_coil_sensitivity_maps(self, csm):
        '''
        Specifies the coil sensitivity maps to be used by the model.
        csm: CsmData
        '''
        if not isinstance(csm, mrpro.data.CsmData):
            raise ValueError(f'csm must be a CsmData object, got {type(csm).__name__}.')
        self.csm_op = mrpro.operators.SensitivityOp(csm)
        self._build_operator()

    def norm(self, num_iter=2, verb=0):
        '''Computes the norm of the forward projection operator.
        '''
        initial_value = torch.randn(self.domain_shape, dtype=self._dtype, device=self._device)
        r = self.handle.operator_norm(initial_value=initial_value, dim=None, max_iterations=num_iter)
        return float(r.squeeze())

    def forward(self, image):
        '''
        Projects an image into (simulated) acquisitions space.
        The resulting acquisition data simulates the actual data
        expected to be received from the scanner.
        image: ImageData
        '''
        _check_data(image, ImageData, 'image')
        ad = AcquisitionData()
        ad._kdata = mrpro.data.KData(
            self.acqs_header.clone(), self.handle(image._idata.data)[0], self.acqs_traj.clone()
        )
        return ad

    def backward(self, ad):
        '''
        Back-projects acquisition data into image space using a complex
        transpose of the forward projection.
        ad: AcquisitionData
        '''
        _check_data(ad, AcquisitionData, 'ad')
        image = ImageData()
        image._idata = mrpro.data.IData.from_tensor_and_kheader(
            self.handle.H(ad._kdata.data)[0], ad._kdata.header.clone()
        )
        return image

    def inverse(self, ad, dcw=None):
        '''
        Weights acquisition data with k-space density prior to back-projection
        into image space using a complex transpose of the forward projection.
        ad: AcquisitionData
        dcw: torch.Tensor with the density weights; if None, the density compensation
             operator built from the trajectory is used
        '''
        _check_data(ad, AcquisitionData, 'ad')
        if dcw is not None:
            weighted = ad._kdata.data * torch.as_tensor(dcw, dtype=ad._kdata.data.dtype)
        else:
            if self.dcf_op is None:
                raise ValueError('No density compensation operator available, please pass dcw.')
            weighted = self.dcf_op(ad._kdata.data)[0]

        image = ImageData()
        image._idata = mrpro.data.IData.from_tensor_and_kheader(self.handle.H(weighted)[0], ad._kdata.header)
        return image

    def direct(self, image, out=None):
        '''Alias of forward

           Added for CCPi CIL compatibility
           https://github.com/SyneRBI/SIRF/pull/237#issuecomment-439894266
        '''
        tmp = self.forward(image)
        if out is not None:
            _assign_kdata(out, tmp)
            return
        return tmp

    def adjoint(self, ad, out=None):
        '''Alias of backward

           Added for CCPi CIL compatibility
           https://github.com/SyneRBI/SIRF/pull/237#issuecomment-439894266
        '''
        tmp = self.backward(ad)
        if out is not None:
            _assign_idata(out, tmp)
            return
        return tmp

    def is_affine(self):
        '''Returns if the acquisition model is affine (i.e. corresponding to A*x+b)'''
        return True

    def is_linear(self):
        '''Returns whether the acquisition model is linear (i.e. corresponding to A*x, with zero background term)'''
        return True

    def range_geometry(self):
        '''Returns the template of AcquisitionData'''
        geom = AcquisitionData()
        geom.handle = mrpro.data.KData(
            self.acqs_header.clone(),
            torch.zeros(self.range_shape, dtype=self._dtype, device=self._device),
            self.acqs_traj.clone(),
        )
        return geom

    def domain_geometry(self):
        '''Returns the template of ImageData'''
        geom = ImageData()
        geom.handle = mrpro.data.IData.from_tensor_and_kheader(
            torch.zeros(self.domain_shape, dtype=self._dtype, device=self._device),
            self.acqs_header.clone(),
        )
        return geom
    
    def cuda(self):
        self.handle.cuda()
        
    def cpu(self):
        self.handle.cpu()
