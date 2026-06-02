import os

import numpy as np
import pyrender
from trimesh import Trimesh

from samesh.data.common import NumpyTensor

SHADERS_PATH = os.path.join(os.path.dirname(__file__), 'shaders')


class ShaderCache:
    def __init__(self, shader_name: str):
        self.program = None
        self.vert_path = f'{SHADERS_PATH}/{shader_name}.vert'
        self.frag_path = f'{SHADERS_PATH}/{shader_name}.frag'

    def get_program(self, vertex_shader, fragment_shader, geometry_shader=None, defines=None):
        self.program = self.program or pyrender.shader_program.ShaderProgram(
            self.vert_path, self.frag_path, defines=defines
        )
        return self.program


class NormalShaderCache(ShaderCache):
    def __init__(self):
        super().__init__('normal')


class BarycentricShaderCache(ShaderCache):
    def __init__(self):
        super().__init__('barycentric')


class FaceidShaderCache(ShaderCache):
    def __init__(self):
        super().__init__('faceid')