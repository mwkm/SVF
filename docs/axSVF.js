/**
 * axSVF.js — Sub-window Variance Filter (SVF) for WebGL2 & WebGPU
 *
 * Based on Kin-Ming Wong & Tien-Tsin Wong (2016),
 * "High Quality GPU-efficient Image Detail Manipulation" (GPU Zen).
 *
 * Single-pass edge-aware decomposition:
 *   input image -> { filtered (base), residue (input - filtered) }
 *
 * Pipeline (5 GPU passes per call, arbitrary resolution, no SAT cancellation):
 *   1. boxH     : horizontal means of I & I^2 over full [-r..r] and sub-window [-r..0]
 *   2. boxV     : vertical means -> full mean uG, full variance vG, quadrant variance vSub
 *   3. perPatch : 4 shifted quadrant lookups -> ak = max_c(min(vMax/(eps+vMin), 1)), bk = uG*(1-ak)
 *   4. abBoxH   : horizontal mean of packed (bk.rgb, ak)
 *   5. decomp   : vertical mean -> filtered = ai * I + bi, residue = I - filtered
 */

// ---------------------------------------------------------------------------
// Shared helper: extract normalized Float32 RGBA pixels from any image source
// ---------------------------------------------------------------------------

function extractRGBAFloat32(source) {
  let width, height, u8;

  if (source instanceof ImageData) {
    width = source.width;
    height = source.height;
    u8 = source.data;
  } else {
    width = source.naturalWidth || source.videoWidth || source.width;
    height = source.naturalHeight || source.videoHeight || source.height;
    if (!width || !height) {
      throw new Error('axSVF: invalid image source dimensions');
    }
    const tmp = document.createElement('canvas');
    tmp.width = width;
    tmp.height = height;
    const ctx = tmp.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(source, 0, 0, width, height);
    u8 = ctx.getImageData(0, 0, width, height).data;
  }

  const f32 = new Float32Array(width * height * 4);
  const inv255 = 1.0 / 255.0;
  for (let i = 0; i < u8.length; i += 4) {
    f32[i]     = u8[i]     * inv255;
    f32[i + 1] = u8[i + 1] * inv255;
    f32[i + 2] = u8[i + 2] * inv255;
    f32[i + 3] = 1.0;
  }
  return { width, height, data: f32 };
}

const PREVIEW_MODES = {
  image: 0,
  residue: 1,
  compose: 2,
  split: 3,
  'split-residue': 4,
};

// ---------------------------------------------------------------------------
// WebGL2 Backend (GLSL ES 3.00 fragment shaders + MRT)
// ---------------------------------------------------------------------------

const GLSL_FULLSCREEN_VS = `#version 300 es
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const GLSL_BOX_H_FS = `#version 300 es
precision highp float;
uniform sampler2D uInput;
uniform int uRadius;
uniform int uWidth;
layout(location = 0) out vec4 oFullI;
layout(location = 1) out vec4 oFullI2;
layout(location = 2) out vec4 oSubI;
layout(location = 3) out vec4 oSubI2;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec3 sumFI = vec3(0.0), sumFI2 = vec3(0.0);
  vec3 sumSI = vec3(0.0), sumSI2 = vec3(0.0);
  int maxX = uWidth - 1;

  for (int dx = -uRadius; dx <= uRadius; dx++) {
    vec3 c = texelFetch(uInput, ivec2(clamp(p.x + dx, 0, maxX), p.y), 0).rgb;
    vec3 c2 = c * c;
    sumFI += c;
    sumFI2 += c2;
    if (dx <= 0) {
      sumSI += c;
      sumSI2 += c2;
    }
  }

  float invF = 1.0 / float(uRadius * 2 + 1);
  float invS = 1.0 / float(uRadius + 1);
  oFullI  = vec4(sumFI  * invF, 1.0);
  oFullI2 = vec4(sumFI2 * invF, 1.0);
  oSubI   = vec4(sumSI  * invS, 1.0);
  oSubI2  = vec4(sumSI2 * invS, 1.0);
}`;

const GLSL_BOX_V_FS = `#version 300 es
precision highp float;
uniform sampler2D uFullI;
uniform sampler2D uFullI2;
uniform sampler2D uSubI;
uniform sampler2D uSubI2;
uniform int uRadius;
uniform int uHeight;
layout(location = 0) out vec4 oMeanG;
layout(location = 1) out vec4 oVarG;
layout(location = 2) out vec4 oVarSub;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec3 sumFI = vec3(0.0), sumFI2 = vec3(0.0);
  vec3 sumSI = vec3(0.0), sumSI2 = vec3(0.0);
  int maxY = uHeight - 1;

  for (int dy = -uRadius; dy <= uRadius; dy++) {
    ivec2 sc = ivec2(p.x, clamp(p.y + dy, 0, maxY));
    sumFI  += texelFetch(uFullI,  sc, 0).rgb;
    sumFI2 += texelFetch(uFullI2, sc, 0).rgb;
    if (dy <= 0) {
      sumSI  += texelFetch(uSubI,  sc, 0).rgb;
      sumSI2 += texelFetch(uSubI2, sc, 0).rgb;
    }
  }

  float invF = 1.0 / float(uRadius * 2 + 1);
  float invS = 1.0 / float(uRadius + 1);
  vec3 uG = sumFI * invF;
  vec3 vG = max(sumFI2 * invF - uG * uG, vec3(0.0));
  vec3 uS = sumSI * invS;
  vec3 vS = max(sumSI2 * invS - uS * uS, vec3(0.0));

  oMeanG  = vec4(uG, 1.0);
  oVarG   = vec4(vG, 1.0);
  oVarSub = vec4(vS, 1.0);
}`;

const GLSL_PER_PATCH_FS = `#version 300 es
precision highp float;
uniform sampler2D uMeanG;
uniform sampler2D uVarG;
uniform sampler2D uVarSub;
uniform int uRadius;
uniform int uWidth;
uniform int uHeight;
uniform float uEpsilon;
layout(location = 0) out vec4 oAB;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  int xr = min(p.x + uRadius, uWidth - 1);
  int yr = min(p.y + uRadius, uHeight - 1);

  vec3 uG = texelFetch(uMeanG,  p, 0).rgb;
  vec3 vG = texelFetch(uVarG,   p, 0).rgb;
  vec3 vA = texelFetch(uVarSub, p, 0).rgb;
  vec3 vB = texelFetch(uVarSub, ivec2(p.x, yr), 0).rgb;
  vec3 vC = texelFetch(uVarSub, ivec2(xr, p.y), 0).rgb;
  vec3 vD = texelFetch(uVarSub, ivec2(xr, yr),  0).rgb;

  vec3 vMin = min(min(vA, vB), min(vC, vD));
  vec3 vMax = max(vG, max(max(vA, vB), max(vC, vD)));

  // Scalar preservation across RGB avoids chroma shift along edges
  vec3 akRgb = min(vMax / (vec3(uEpsilon) + vMin), vec3(1.0));
  float ak = max(akRgb.r, max(akRgb.g, akRgb.b));
  vec3 bk = uG * (1.0 - ak);

  oAB = vec4(bk, ak);
}`;

const GLSL_AB_H_FS = `#version 300 es
precision highp float;
uniform sampler2D uAB;
uniform int uRadius;
uniform int uWidth;
layout(location = 0) out vec4 oABH;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 sum = vec4(0.0);
  int maxX = uWidth - 1;
  for (int dx = -uRadius; dx <= uRadius; dx++) {
    sum += texelFetch(uAB, ivec2(clamp(p.x + dx, 0, maxX), p.y), 0);
  }
  oABH = sum / float(uRadius * 2 + 1);
}`;

const GLSL_DECOMP_FS = `#version 300 es
precision highp float;
uniform sampler2D uInput;
uniform sampler2D uABH;
uniform int uRadius;
uniform int uHeight;
layout(location = 0) out vec4 oFiltered;
layout(location = 1) out vec4 oResidue;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 sum = vec4(0.0);
  int maxY = uHeight - 1;
  for (int dy = -uRadius; dy <= uRadius; dy++) {
    sum += texelFetch(uABH, ivec2(p.x, clamp(p.y + dy, 0, maxY)), 0);
  }
  vec4 ab = sum / float(uRadius * 2 + 1);
  vec3 org = texelFetch(uInput, p, 0).rgb;
  vec3 filtered = ab.a * org + ab.rgb;

  oFiltered = vec4(filtered, 1.0);
  oResidue  = vec4(org - filtered, 1.0);
}`;

const GLSL_PREVIEW_FS = `#version 300 es
precision highp float;
uniform sampler2D uTex0;    // primary image, base, or residue
uniform sampler2D uTex1;    // residue 1 (fine)
uniform sampler2D uTex2;    // residue 2 (medium)
uniform sampler2D uBefore;  // original image for A/B split
uniform int uMode;          // 0=image, 1=residue, 2=compose, 3=split, 4=split-residue
uniform vec2 uOutSize;
uniform vec2 uTexSize;
uniform float uGain;
uniform float uW1;
uniform float uW2;
uniform float uSplit;
out vec4 oColor;

vec3 sampleBilinear(sampler2D t, vec2 uv) {
  vec2 pos = uv * uTexSize - 0.5;
  vec2 f = fract(pos);
  ivec2 p0 = ivec2(floor(pos));
  ivec2 maxP = ivec2(uTexSize) - 1;
  ivec2 p00 = clamp(p0, ivec2(0), maxP);
  ivec2 p10 = clamp(p0 + ivec2(1, 0), ivec2(0), maxP);
  ivec2 p01 = clamp(p0 + ivec2(0, 1), ivec2(0), maxP);
  ivec2 p11 = clamp(p0 + ivec2(1, 1), ivec2(0), maxP);
  vec3 c00 = texelFetch(t, p00, 0).rgb;
  vec3 c10 = texelFetch(t, p10, 0).rgb;
  vec3 c01 = texelFetch(t, p01, 0).rgb;
  vec3 c11 = texelFetch(t, p11, 0).rgb;
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

void main() {
  // Flip Y from default framebuffer (bottom-left) to image coordinates (top-left)
  vec2 uv = vec2(gl_FragCoord.x / uOutSize.x, 1.0 - gl_FragCoord.y / uOutSize.y);
  vec3 rgb;

  if (uMode == 0) {
    rgb = sampleBilinear(uTex0, uv);
  } else if (uMode == 1) {
    rgb = uGain * sampleBilinear(uTex0, uv) + vec3(0.5);
  } else if (uMode == 2) {
    rgb = sampleBilinear(uTex0, uv)
        + uW1 * sampleBilinear(uTex1, uv)
        + uW2 * sampleBilinear(uTex2, uv);
  } else if (uMode == 3) {
    rgb = (uv.x < uSplit)
        ? sampleBilinear(uBefore, uv)
        : sampleBilinear(uTex0, uv)
          + uW1 * sampleBilinear(uTex1, uv)
          + uW2 * sampleBilinear(uTex2, uv);
  } else {
    rgb = (uv.x < uSplit)
        ? sampleBilinear(uBefore, uv)
        : uGain * sampleBilinear(uTex0, uv) + vec3(0.5);
  }

  oColor = vec4(clamp(rgb, 0.0, 1.0), 1.0);
}`;

class WebGL2Backend {
  constructor() {
    this.canvas = document.createElement('canvas');
    const gl = this.canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: true,
      premultipliedAlpha: false,
    });
    if (!gl) throw new Error('axSVF: WebGL2 is not supported in this browser');
    if (!gl.getExtension('EXT_color_buffer_float')) {
      throw new Error('axSVF: WebGL2 EXT_color_buffer_float extension unavailable');
    }

    this.gl = gl;
    this.vao = gl.createVertexArray();
    this.fbo = gl.createFramebuffer();
    this.scratch = null;

    this.progBoxH     = this._link(GLSL_FULLSCREEN_VS, GLSL_BOX_H_FS);
    this.progBoxV     = this._link(GLSL_FULLSCREEN_VS, GLSL_BOX_V_FS);
    this.progPerPatch = this._link(GLSL_FULLSCREEN_VS, GLSL_PER_PATCH_FS);
    this.progABH      = this._link(GLSL_FULLSCREEN_VS, GLSL_AB_H_FS);
    this.progDecomp   = this._link(GLSL_FULLSCREEN_VS, GLSL_DECOMP_FS);
    this.progPreview  = this._link(GLSL_FULLSCREEN_VS, GLSL_PREVIEW_FS);

    this.dummyTex = this._allocTex(1, 1, new Float32Array([0, 0, 0, 1]));
  }

  _compile(type, src) {
    const gl = this.gl;
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error(`axSVF WebGL2 shader error: ${log}`);
    }
    return sh;
  }

  _link(vsSrc, fsSrc) {
    const gl = this.gl;
    const vs = this._compile(gl.VERTEX_SHADER, vsSrc);
    const fs = this._compile(gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(`axSVF WebGL2 link error: ${gl.getProgramInfoLog(prog)}`);
    }
    return prog;
  }

  _allocTex(width, height, data = null) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, width, height, 0, gl.RGBA, gl.FLOAT, data);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return { backend: 'webgl2', width, height, handle: tex };
  }

  _ensureScratch(width, height) {
    if (this.scratch && this.scratch.width === width && this.scratch.height === height) {
      return this.scratch;
    }
    this._destroyScratch();
    this.scratch = {
      width,
      height,
      hFullI:  this._allocTex(width, height),
      hFullI2: this._allocTex(width, height),
      hSubI:   this._allocTex(width, height),
      hSubI2:  this._allocTex(width, height),
      meanG:   this._allocTex(width, height),
      varG:    this._allocTex(width, height),
      varSub:  this._allocTex(width, height),
      ab:      this._allocTex(width, height),
      abH:     this._allocTex(width, height),
    };
    return this.scratch;
  }

  _destroyScratch() {
    if (!this.scratch) return;
    for (const k of ['hFullI', 'hFullI2', 'hSubI', 'hSubI2', 'meanG', 'varG', 'varSub', 'ab', 'abH']) {
      this.destroyImage(this.scratch[k]);
    }
    this.scratch = null;
  }

  _drawPass(prog, targets, textures, uniforms, width, height) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    const attachments = [];
    for (let i = 0; i < 4; i++) {
      if (i < targets.length) {
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, targets[i].handle, 0);
        attachments.push(gl.COLOR_ATTACHMENT0 + i);
      } else {
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, null, 0);
      }
    }
    gl.drawBuffers(attachments);
    gl.viewport(0, 0, width, height);
    gl.useProgram(prog);

    for (let i = 0; i < textures.length; i++) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, textures[i].tex.handle);
      gl.uniform1i(gl.getUniformLocation(prog, textures[i].name), i);
    }
    for (const [name, type, val] of uniforms) {
      const loc = gl.getUniformLocation(prog, name);
      if (type === '1i') gl.uniform1i(loc, val);
      else if (type === '1f') gl.uniform1f(loc, val);
      else if (type === '2f') gl.uniform2f(loc, val[0], val[1]);
    }

    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  createImage(source) {
    const { width, height, data } = extractRGBAFloat32(source);
    return this._allocTex(width, height, data);
  }

  filter(input, { radius = 3, epsilon = 0.011 } = {}, out = null) {
    const t0 = performance.now();
    const { width, height } = input;
    const r = Math.max(1, Math.round(radius));
    const eps = Math.max(1e-6, epsilon);
    const s = this._ensureScratch(width, height);

    const filtered = (out && out.filtered && out.filtered.backend === 'webgl2' &&
      out.filtered.width === width && out.filtered.height === height)
      ? out.filtered : this._allocTex(width, height);
    const residue = (out && out.residue && out.residue.backend === 'webgl2' &&
      out.residue.width === width && out.residue.height === height)
      ? out.residue : this._allocTex(width, height);

    this._drawPass(
      this.progBoxH,
      [s.hFullI, s.hFullI2, s.hSubI, s.hSubI2],
      [{ name: 'uInput', tex: input }],
      [['uRadius', '1i', r], ['uWidth', '1i', width]],
      width, height
    );

    this._drawPass(
      this.progBoxV,
      [s.meanG, s.varG, s.varSub],
      [
        { name: 'uFullI',  tex: s.hFullI },
        { name: 'uFullI2', tex: s.hFullI2 },
        { name: 'uSubI',   tex: s.hSubI },
        { name: 'uSubI2',  tex: s.hSubI2 },
      ],
      [['uRadius', '1i', r], ['uHeight', '1i', height]],
      width, height
    );

    this._drawPass(
      this.progPerPatch,
      [s.ab],
      [
        { name: 'uMeanG',  tex: s.meanG },
        { name: 'uVarG',   tex: s.varG },
        { name: 'uVarSub', tex: s.varSub },
      ],
      [
        ['uRadius', '1i', r],
        ['uWidth', '1i', width],
        ['uHeight', '1i', height],
        ['uEpsilon', '1f', eps],
      ],
      width, height
    );

    this._drawPass(
      this.progABH,
      [s.abH],
      [{ name: 'uAB', tex: s.ab }],
      [['uRadius', '1i', r], ['uWidth', '1i', width]],
      width, height
    );

    this._drawPass(
      this.progDecomp,
      [filtered, residue],
      [
        { name: 'uInput', tex: input },
        { name: 'uABH',   tex: s.abH },
      ],
      [['uRadius', '1i', r], ['uHeight', '1i', height]],
      width, height
    );

    this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, null);
    return { filtered, residue, timeMs: performance.now() - t0 };
  }

  preview(targetCanvas, opts) {
    const gl = this.gl;
    const mode = PREVIEW_MODES[opts.mode || 'image'] ?? 0;
    const tex0 = opts.image || opts.base || opts.residue;
    if (!tex0) return Promise.resolve();

    const outW = targetCanvas.width || tex0.width;
    const outH = targetCanvas.height || tex0.height;
    if (this.canvas.width !== outW || this.canvas.height !== outH) {
      this.canvas.width = outW;
      this.canvas.height = outH;
    }

    const r1 = (opts.residues && opts.residues[0]) || this.dummyTex;
    const r2 = (opts.residues && opts.residues[1]) || this.dummyTex;
    const before = opts.before || tex0;

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, outW, outH);
    gl.useProgram(this.progPreview);

    const binds = [
      ['uTex0', tex0],
      ['uTex1', r1],
      ['uTex2', r2],
      ['uBefore', before],
    ];
    for (let i = 0; i < binds.length; i++) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, binds[i][1].handle);
      gl.uniform1i(gl.getUniformLocation(this.progPreview, binds[i][0]), i);
    }

    gl.uniform1i(gl.getUniformLocation(this.progPreview, 'uMode'), mode);
    gl.uniform2f(gl.getUniformLocation(this.progPreview, 'uOutSize'), outW, outH);
    gl.uniform2f(gl.getUniformLocation(this.progPreview, 'uTexSize'), tex0.width, tex0.height);
    gl.uniform1f(gl.getUniformLocation(this.progPreview, 'uGain'), opts.gain ?? 5.0);
    gl.uniform1f(gl.getUniformLocation(this.progPreview, 'uW1'), (opts.weights && opts.weights[0]) ?? 1.0);
    gl.uniform1f(gl.getUniformLocation(this.progPreview, 'uW2'), (opts.weights && opts.weights[1]) ?? 1.0);
    gl.uniform1f(gl.getUniformLocation(this.progPreview, 'uSplit'), opts.split ?? 0.5);

    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // GPU-accelerated canvas-to-canvas blit
    targetCanvas.getContext('2d').drawImage(this.canvas, 0, 0, outW, outH);
    return Promise.resolve();
  }

  destroyImage(tex) {
    if (tex && tex.backend === 'webgl2' && tex.handle) {
      this.gl.deleteTexture(tex.handle);
      tex.handle = null;
    }
  }

  dispose() {
    this._destroyScratch();
    this.destroyImage(this.dummyTex);
    const gl = this.gl;
    for (const p of [this.progBoxH, this.progBoxV, this.progPerPatch, this.progABH, this.progDecomp, this.progPreview]) {
      gl.deleteProgram(p);
    }
    gl.deleteFramebuffer(this.fbo);
    gl.deleteVertexArray(this.vao);
  }
}

// ---------------------------------------------------------------------------
// WebGPU Backend (WGSL Compute Shaders + Hardware/Software-Safe Preview)
// ---------------------------------------------------------------------------

const WGSL_COMMON_PARAMS = `
struct Params {
  width: i32,
  height: i32,
  radius: i32,
  _pad: i32,
  epsilon: f32,
  _p1: f32,
  _p2: f32,
  _p3: f32,
};
`;

const WGSL_BOX_H = `${WGSL_COMMON_PARAMS}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var tInput:  texture_2d<f32>;
@group(0) @binding(2) var oFullI:  texture_storage_2d<rgba32float, write>;
@group(0) @binding(3) var oFullI2: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var oSubI:   texture_storage_2d<rgba32float, write>;
@group(0) @binding(5) var oSubI2:  texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= P.width || y >= P.height) { return; }

  var sumFI = vec3<f32>(0.0); var sumFI2 = vec3<f32>(0.0);
  var sumSI = vec3<f32>(0.0); var sumSI2 = vec3<f32>(0.0);
  let maxX = P.width - 1;

  for (var dx: i32 = -P.radius; dx <= P.radius; dx = dx + 1) {
    let c = textureLoad(tInput, vec2<i32>(clamp(x + dx, 0, maxX), y), 0).rgb;
    let c2 = c * c;
    sumFI += c;
    sumFI2 += c2;
    if (dx <= 0) {
      sumSI += c;
      sumSI2 += c2;
    }
  }

  let invF = 1.0 / f32(P.radius * 2 + 1);
  let invS = 1.0 / f32(P.radius + 1);
  let coord = vec2<i32>(x, y);
  textureStore(oFullI,  coord, vec4<f32>(sumFI  * invF, 1.0));
  textureStore(oFullI2, coord, vec4<f32>(sumFI2 * invF, 1.0));
  textureStore(oSubI,   coord, vec4<f32>(sumSI  * invS, 1.0));
  textureStore(oSubI2,  coord, vec4<f32>(sumSI2 * invS, 1.0));
}`;

const WGSL_BOX_V = `${WGSL_COMMON_PARAMS}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var tFullI:  texture_2d<f32>;
@group(0) @binding(2) var tFullI2: texture_2d<f32>;
@group(0) @binding(3) var tSubI:   texture_2d<f32>;
@group(0) @binding(4) var tSubI2:  texture_2d<f32>;
@group(0) @binding(5) var oMeanG:  texture_storage_2d<rgba32float, write>;
@group(0) @binding(6) var oVarG:   texture_storage_2d<rgba32float, write>;
@group(0) @binding(7) var oVarSub: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= P.width || y >= P.height) { return; }

  var sumFI = vec3<f32>(0.0); var sumFI2 = vec3<f32>(0.0);
  var sumSI = vec3<f32>(0.0); var sumSI2 = vec3<f32>(0.0);
  let maxY = P.height - 1;

  for (var dy: i32 = -P.radius; dy <= P.radius; dy = dy + 1) {
    let sc = vec2<i32>(x, clamp(y + dy, 0, maxY));
    sumFI  += textureLoad(tFullI,  sc, 0).rgb;
    sumFI2 += textureLoad(tFullI2, sc, 0).rgb;
    if (dy <= 0) {
      sumSI  += textureLoad(tSubI,  sc, 0).rgb;
      sumSI2 += textureLoad(tSubI2, sc, 0).rgb;
    }
  }

  let invF = 1.0 / f32(P.radius * 2 + 1);
  let invS = 1.0 / f32(P.radius + 1);
  let uG = sumFI * invF;
  let vG = max(sumFI2 * invF - uG * uG, vec3<f32>(0.0));
  let uS = sumSI * invS;
  let vS = max(sumSI2 * invS - uS * uS, vec3<f32>(0.0));

  let coord = vec2<i32>(x, y);
  textureStore(oMeanG,  coord, vec4<f32>(uG, 1.0));
  textureStore(oVarG,   coord, vec4<f32>(vG, 1.0));
  textureStore(oVarSub, coord, vec4<f32>(vS, 1.0));
}`;

const WGSL_PER_PATCH = `${WGSL_COMMON_PARAMS}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var tMeanG:  texture_2d<f32>;
@group(0) @binding(2) var tVarG:   texture_2d<f32>;
@group(0) @binding(3) var tVarSub: texture_2d<f32>;
@group(0) @binding(4) var oAB:     texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= P.width || y >= P.height) { return; }

  let xr = min(x + P.radius, P.width - 1);
  let yr = min(y + P.radius, P.height - 1);
  let coord = vec2<i32>(x, y);

  let uG = textureLoad(tMeanG,  coord, 0).rgb;
  let vG = textureLoad(tVarG,   coord, 0).rgb;
  let vA = textureLoad(tVarSub, coord, 0).rgb;
  let vB = textureLoad(tVarSub, vec2<i32>(x, yr), 0).rgb;
  let vC = textureLoad(tVarSub, vec2<i32>(xr, y), 0).rgb;
  let vD = textureLoad(tVarSub, vec2<i32>(xr, yr), 0).rgb;

  let vMin = min(min(vA, vB), min(vC, vD));
  let vMax = max(vG, max(max(vA, vB), max(vC, vD)));

  let akRgb = min(vMax / (vec3<f32>(P.epsilon) + vMin), vec3<f32>(1.0));
  let ak = max(akRgb.r, max(akRgb.g, akRgb.b));
  let bk = uG * (1.0 - ak);

  textureStore(oAB, coord, vec4<f32>(bk, ak));
}`;

const WGSL_AB_H = `${WGSL_COMMON_PARAMS}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var tAB:  texture_2d<f32>;
@group(0) @binding(2) var oABH: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= P.width || y >= P.height) { return; }

  var sum = vec4<f32>(0.0);
  let maxX = P.width - 1;
  for (var dx: i32 = -P.radius; dx <= P.radius; dx = dx + 1) {
    sum += textureLoad(tAB, vec2<i32>(clamp(x + dx, 0, maxX), y), 0);
  }
  textureStore(oABH, vec2<i32>(x, y), sum / f32(P.radius * 2 + 1));
}`;

const WGSL_DECOMP = `${WGSL_COMMON_PARAMS}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var tInput:    texture_2d<f32>;
@group(0) @binding(2) var tABH:      texture_2d<f32>;
@group(0) @binding(3) var oFiltered: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var oResidue:  texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let x = i32(gid.x);
  let y = i32(gid.y);
  if (x >= P.width || y >= P.height) { return; }

  var sum = vec4<f32>(0.0);
  let maxY = P.height - 1;
  for (var dy: i32 = -P.radius; dy <= P.radius; dy = dy + 1) {
    sum += textureLoad(tABH, vec2<i32>(x, clamp(y + dy, 0, maxY)), 0);
  }
  let ab = sum / f32(P.radius * 2 + 1);
  let coord = vec2<i32>(x, y);
  let org = textureLoad(tInput, coord, 0).rgb;
  let filtered = ab.a * org + ab.rgb;

  textureStore(oFiltered, coord, vec4<f32>(filtered, 1.0));
  textureStore(oResidue,  coord, vec4<f32>(org - filtered, 1.0));
}`;

const WGSL_PREVIEW = `
struct PreviewParams {
  outW: f32,
  outH: f32,
  texW: f32,
  texH: f32,
  gain: f32,
  w1: f32,
  w2: f32,
  split: f32,
  mode: i32,
  _p1: i32,
  _p2: i32,
  _p3: i32,
};

@group(0) @binding(0) var<uniform> U: PreviewParams;
@group(0) @binding(1) var tTex0:   texture_2d<f32>;
@group(0) @binding(2) var tTex1:   texture_2d<f32>;
@group(0) @binding(3) var tTex2:   texture_2d<f32>;
@group(0) @binding(4) var tBefore: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vid & 2u) * 2.0 - 1.0;
  return vec4<f32>(x, y, 0.0, 1.0);
}

fn sampleBilinear(t: texture_2d<f32>, uv: vec2<f32>) -> vec3<f32> {
  let sz = vec2<f32>(U.texW, U.texH);
  let pos = uv * sz - 0.5;
  let f = fract(pos);
  let p0 = vec2<i32>(floor(pos));
  let maxP = vec2<i32>(i32(U.texW) - 1, i32(U.texH) - 1);
  let p00 = clamp(p0, vec2<i32>(0), maxP);
  let p10 = clamp(p0 + vec2<i32>(1, 0), vec2<i32>(0), maxP);
  let p01 = clamp(p0 + vec2<i32>(0, 1), vec2<i32>(0), maxP);
  let p11 = clamp(p0 + vec2<i32>(1, 1), vec2<i32>(0), maxP);
  let c00 = textureLoad(t, p00, 0).rgb;
  let c10 = textureLoad(t, p10, 0).rgb;
  let c01 = textureLoad(t, p01, 0).rgb;
  let c11 = textureLoad(t, p11, 0).rgb;
  return mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
}

@fragment
fn fs_main(@builtin(position) fragPos: vec4<f32>) -> @location(0) vec4<f32> {
  let uv = vec2<f32>(fragPos.x / U.outW, fragPos.y / U.outH);
  var rgb: vec3<f32>;

  if (U.mode == 0) {
    rgb = sampleBilinear(tTex0, uv);
  } else if (U.mode == 1) {
    rgb = U.gain * sampleBilinear(tTex0, uv) + vec3<f32>(0.5);
  } else if (U.mode == 2) {
    rgb = sampleBilinear(tTex0, uv)
        + U.w1 * sampleBilinear(tTex1, uv)
        + U.w2 * sampleBilinear(tTex2, uv);
  } else if (U.mode == 3) {
    if (uv.x < U.split) {
      rgb = sampleBilinear(tBefore, uv);
    } else {
      rgb = sampleBilinear(tTex0, uv)
          + U.w1 * sampleBilinear(tTex1, uv)
          + U.w2 * sampleBilinear(tTex2, uv);
    }
  } else {
    if (uv.x < U.split) {
      rgb = sampleBilinear(tBefore, uv);
    } else {
      rgb = U.gain * sampleBilinear(tTex0, uv) + vec3<f32>(0.5);
    }
  }
  return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}`;

function isSoftwareAdapter(adapter) {
  if (!adapter) return true;
  if (adapter.isFallbackAdapter) return true;
  const info = adapter.info || {};
  if (info.isFallbackAdapter) return true;
  const tag = `${info.architecture || ''} ${info.description || ''}`.toLowerCase();
  return tag.includes('swiftshader') || tag.includes('llvmpipe') || tag.includes('software');
}

class WebGPUBackend {
  static async create() {
    if (!navigator.gpu) {
      throw new Error('axSVF: WebGPU is not supported in this browser');
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
      throw new Error('axSVF: no WebGPU adapter available');
    }
    const device = await adapter.requestDevice();
    return new WebGPUBackend(device, isSoftwareAdapter(adapter));
  }

  constructor(device, softwareAdapter) {
    this.device = device;
    this.useReadbackPreview = softwareAdapter;
    this.disposed = false;
    this.scratch = null;
    this._previewChain = Promise.resolve();

    // Hardware GPUs use zero-copy canvas swapchain; software adapters render to an rgba8unorm texture
    if (!this.useReadbackPreview) {
      this.canvas = document.createElement('canvas');
      this.ctx = this.canvas.getContext('webgpu');
      this.previewFormat = navigator.gpu.getPreferredCanvasFormat();
      this.ctx.configure({
        device,
        format: this.previewFormat,
        alphaMode: 'opaque',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
    } else {
      this.canvas = null;
      this.ctx = null;
      this.previewFormat = 'rgba8unorm';
    }

    this.paramBuf = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.previewBuf = device.createBuffer({
      size: 48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Explicit bind group layouts with 'unfilterable-float' so rgba32float works everywhere
    const mkCompute = (code, nRead, nWrite) => {
      const entries = [{
        binding: 0,
        visibility: GPUShaderStage.COMPUTE,
        buffer: { type: 'uniform' },
      }];
      for (let i = 0; i < nRead; i++) {
        entries.push({
          binding: 1 + i,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float' },
        });
      }
      for (let i = 0; i < nWrite; i++) {
        entries.push({
          binding: 1 + nRead + i,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'rgba32float' },
        });
      }
      const bgl = device.createBindGroupLayout({ entries });
      return device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
      });
    };

    this.pipeBoxH     = mkCompute(WGSL_BOX_H, 1, 4);
    this.pipeBoxV     = mkCompute(WGSL_BOX_V, 4, 3);
    this.pipePerPatch = mkCompute(WGSL_PER_PATCH, 3, 1);
    this.pipeABH      = mkCompute(WGSL_AB_H, 1, 1);
    this.pipeDecomp   = mkCompute(WGSL_DECOMP, 2, 2);

    const previewBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
      ],
    });
    const previewMod = device.createShaderModule({ code: WGSL_PREVIEW });
    this.pipePreview = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [previewBgl] }),
      vertex:   { module: previewMod, entryPoint: 'vs_main' },
      fragment: { module: previewMod, entryPoint: 'fs_main', targets: [{ format: this.previewFormat }] },
      primitive: { topology: 'triangle-list' },
    });

    this.dummyTex = this._allocTex(1, 1);
    this._uploadFloat32(this.dummyTex.handle, 1, 1, new Float32Array([0, 0, 0, 1]));
  }

  _allocTex(width, height) {
    const tex = this.device.createTexture({
      size: [width, height],
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST,
    });
    return { backend: 'webgpu', width, height, handle: tex, view: tex.createView() };
  }

  _uploadFloat32(gpuTex, width, height, f32) {
    const rowBytes = width * 16;
    const paddedRowBytes = Math.ceil(rowBytes / 256) * 256;
    let src = f32;
    if (paddedRowBytes !== rowBytes) {
      const padded = new Uint8Array(paddedRowBytes * height);
      const raw = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
      for (let y = 0; y < height; y++) {
        padded.set(raw.subarray(y * rowBytes, (y + 1) * rowBytes), y * paddedRowBytes);
      }
      src = padded;
    }
    this.device.queue.writeTexture(
      { texture: gpuTex },
      src,
      { bytesPerRow: paddedRowBytes, rowsPerImage: height },
      [width, height]
    );
  }

  _ensureScratch(width, height) {
    if (this.scratch && this.scratch.width === width && this.scratch.height === height) {
      return this.scratch;
    }
    this._destroyScratch();
    this.scratch = {
      width,
      height,
      hFullI:  this._allocTex(width, height),
      hFullI2: this._allocTex(width, height),
      hSubI:   this._allocTex(width, height),
      hSubI2:  this._allocTex(width, height),
      meanG:   this._allocTex(width, height),
      varG:    this._allocTex(width, height),
      varSub:  this._allocTex(width, height),
      ab:      this._allocTex(width, height),
      abH:     this._allocTex(width, height),
    };
    return this.scratch;
  }

  _destroyScratch() {
    if (!this.scratch) return;
    for (const k of ['hFullI', 'hFullI2', 'hSubI', 'hSubI2', 'meanG', 'varG', 'varSub', 'ab', 'abH']) {
      this.destroyImage(this.scratch[k]);
    }
    this.scratch = null;
  }

  createImage(source) {
    const { width, height, data } = extractRGBAFloat32(source);
    const tex = this._allocTex(width, height);
    this._uploadFloat32(tex.handle, width, height, data);
    return tex;
  }

  filter(input, { radius = 3, epsilon = 0.011 } = {}, out = null) {
    const t0 = performance.now();
    const { width, height } = input;
    const r = Math.max(1, Math.round(radius));
    const eps = Math.max(1e-6, epsilon);
    const s = this._ensureScratch(width, height);

    const filtered = (out && out.filtered && out.filtered.backend === 'webgpu' &&
      out.filtered.width === width && out.filtered.height === height)
      ? out.filtered : this._allocTex(width, height);
    const residue = (out && out.residue && out.residue.backend === 'webgpu' &&
      out.residue.width === width && out.residue.height === height)
      ? out.residue : this._allocTex(width, height);

    const ab = new ArrayBuffer(32);
    const i32 = new Int32Array(ab);
    const f32 = new Float32Array(ab);
    i32[0] = width;
    i32[1] = height;
    i32[2] = r;
    f32[4] = eps;
    this.device.queue.writeBuffer(this.paramBuf, 0, ab);

    const gx = Math.ceil(width / 16);
    const gy = Math.ceil(height / 16);
    const enc = this.device.createCommandEncoder();

    const dispatch = (pipe, resources) => {
      const entries = [{ binding: 0, resource: { buffer: this.paramBuf } }];
      for (let i = 0; i < resources.length; i++) {
        entries.push({ binding: i + 1, resource: resources[i].view });
      }
      const bg = this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(gx, gy);
      pass.end();
    };

    dispatch(this.pipeBoxH,     [input, s.hFullI, s.hFullI2, s.hSubI, s.hSubI2]);
    dispatch(this.pipeBoxV,     [s.hFullI, s.hFullI2, s.hSubI, s.hSubI2, s.meanG, s.varG, s.varSub]);
    dispatch(this.pipePerPatch, [s.meanG, s.varG, s.varSub, s.ab]);
    dispatch(this.pipeABH,      [s.ab, s.abH]);
    dispatch(this.pipeDecomp,   [input, s.abH, filtered, residue]);

    this.device.queue.submit([enc.finish()]);
    return { filtered, residue, timeMs: performance.now() - t0 };
  }

  _writePreviewUniforms(outW, outH, tex0, opts, mode) {
    const ab = new ArrayBuffer(48);
    const f32 = new Float32Array(ab);
    const i32 = new Int32Array(ab);
    f32[0] = outW;
    f32[1] = outH;
    f32[2] = tex0.width;
    f32[3] = tex0.height;
    f32[4] = opts.gain ?? 5.0;
    f32[5] = (opts.weights && opts.weights[0]) ?? 1.0;
    f32[6] = (opts.weights && opts.weights[1]) ?? 1.0;
    f32[7] = opts.split ?? 0.5;
    i32[8] = mode;
    this.device.queue.writeBuffer(this.previewBuf, 0, ab);
  }

  preview(targetCanvas, opts) {
    const mode = PREVIEW_MODES[opts.mode || 'image'] ?? 0;
    const tex0 = opts.image || opts.base || opts.residue;
    if (!tex0 || this.disposed) return Promise.resolve();

    const outW = targetCanvas.width || tex0.width;
    const outH = targetCanvas.height || tex0.height;
    const r1 = (opts.residues && opts.residues[0]) || this.dummyTex;
    const r2 = (opts.residues && opts.residues[1]) || this.dummyTex;
    const before = opts.before || tex0;

    // Fast path: hardware WebGPU zero-copy canvas swapchain blit
    if (!this.useReadbackPreview) {
      if (this.canvas.width !== outW || this.canvas.height !== outH) {
        this.canvas.width = outW;
        this.canvas.height = outH;
      }
      this._writePreviewUniforms(outW, outH, tex0, opts, mode);
      const bg = this.device.createBindGroup({
        layout: this.pipePreview.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.previewBuf } },
          { binding: 1, resource: tex0.view },
          { binding: 2, resource: r1.view },
          { binding: 3, resource: r2.view },
          { binding: 4, resource: before.view },
        ],
      });
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [{
          view: this.ctx.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });
      pass.setPipeline(this.pipePreview);
      pass.setBindGroup(0, bg);
      pass.draw(3);
      pass.end();
      this.device.queue.submit([enc.finish()]);
      targetCanvas.getContext('2d').drawImage(this.canvas, 0, 0, outW, outH);
      return Promise.resolve();
    }

    // Software/fallback adapter path: render to an offscreen rgba8unorm GPUTexture
    this._previewChain = this._previewChain.then(async () => {
      if (this.disposed || !tex0.view) return;
      const dev = this.device;
      this._writePreviewUniforms(outW, outH, tex0, opts, mode);

      const rt = dev.createTexture({
        size: [outW, outH],
        format: 'rgba8unorm',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      const bg = dev.createBindGroup({
        layout: this.pipePreview.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.previewBuf } },
          { binding: 1, resource: tex0.view },
          { binding: 2, resource: r1.view },
          { binding: 3, resource: r2.view },
          { binding: 4, resource: before.view },
        ],
      });

      const rowBytes = outW * 4;
      const paddedRowBytes = Math.ceil(rowBytes / 256) * 256;
      const readBuf = dev.createBuffer({
        size: paddedRowBytes * outH,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });

      const enc = dev.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [{
          view: rt.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
      });
      pass.setPipeline(this.pipePreview);
      pass.setBindGroup(0, bg);
      pass.draw(3);
      pass.end();
      enc.copyTextureToBuffer({ texture: rt }, { buffer: readBuf, bytesPerRow: paddedRowBytes }, [outW, outH]);
      dev.queue.submit([enc.finish()]);

      await readBuf.mapAsync(GPUMapMode.READ);
      if (!this.disposed) {
        const mapped = new Uint8Array(readBuf.getMappedRange());
        const pixels = new Uint8ClampedArray(outW * outH * 4);
        if (paddedRowBytes === rowBytes) {
          pixels.set(mapped);
        } else {
          for (let y = 0; y < outH; y++) {
            pixels.set(mapped.subarray(y * paddedRowBytes, y * paddedRowBytes + rowBytes), y * rowBytes);
          }
        }
        targetCanvas.getContext('2d').putImageData(new ImageData(pixels, outW, outH), 0, 0);
      }
      readBuf.unmap();
      readBuf.destroy();
      rt.destroy();
    }).catch(() => {});

    return this._previewChain;
  }

  destroyImage(tex) {
    if (tex && tex.backend === 'webgpu' && tex.handle) {
      tex.handle.destroy();
      tex.handle = null;
      tex.view = null;
    }
  }

  dispose() {
    this.disposed = true;
    this._destroyScratch();
    this.destroyImage(this.dummyTex);
    this.paramBuf.destroy();
    this.previewBuf.destroy();
    this.device.destroy();
  }
}

// ---------------------------------------------------------------------------
// Public AxSVF Facade (Hot-Swappable WebGL2 / WebGPU)
// ---------------------------------------------------------------------------

export class AxSVF {
  /** Probe browser support for WebGL2 and WebGPU. */
  static async probeCapabilities() {
    let webgl2 = false;
    try {
      const c = document.createElement('canvas');
      const gl = c.getContext('webgl2');
      webgl2 = !!(gl && gl.getExtension('EXT_color_buffer_float'));
    } catch (_) {
      webgl2 = false;
    }

    let webgpu = false;
    let webgpuIsFallback = false;
    try {
      if (navigator.gpu) {
        const adapter = await navigator.gpu.requestAdapter();
        webgpu = !!adapter;
        webgpuIsFallback = isSoftwareAdapter(adapter);
      }
    } catch (_) {
      webgpu = false;
    }

    return { webgl2, webgpu, webgpuIsFallback };
  }

  /**
   * Create an AxSVF instance.
   * 'auto' picks hardware WebGPU if available, otherwise WebGL2 (falling back to WebGPU if needed).
   * @param {{ backend?: 'auto' | 'webgpu' | 'webgl2' }} [options]
   */
  static async create(options = {}) {
    const caps = await AxSVF.probeCapabilities();
    const pref = options.backend || 'auto';
    const svf = new AxSVF(caps);

    if (pref === 'auto') {
      const pick = (caps.webgpu && !caps.webgpuIsFallback)
        ? 'webgpu'
        : (caps.webgl2 ? 'webgl2' : 'webgpu');
      await svf.setBackend(pick);
    } else {
      await svf.setBackend(pref);
    }
    return svf;
  }

  constructor(capabilities) {
    this._caps = capabilities;
    this._backendName = null;
    this._impl = null;
  }

  get backend() {
    return this._backendName;
  }

  get capabilities() {
    return { ...this._caps };
  }

  /**
   * Switch active GPU backend on the fly ('webgl2' or 'webgpu').
   * Caller re-uploads source images via createImage() after switching.
   */
  async setBackend(name) {
    if (name !== 'webgl2' && name !== 'webgpu') {
      throw new Error(`axSVF: unknown backend "${name}"`);
    }
    if (name === this._backendName && this._impl) return this._backendName;

    const nextImpl = (name === 'webgpu')
      ? await WebGPUBackend.create()
      : new WebGL2Backend();

    if (this._impl) {
      this._impl.dispose();
    }
    this._impl = nextImpl;
    this._backendName = name;
    return this._backendName;
  }

  /** Upload an HTMLImageElement, HTMLCanvasElement, ImageBitmap, or ImageData. */
  createImage(source) {
    return this._impl.createImage(source);
  }

  /**
   * Single-pass Sub-window Variance Filter.
   * @param {object} input Handle from createImage() or a previous pass's filtered output.
   * @param {{ radius?: number, epsilon?: number }} [params]
   * @param {{ filtered?: object, residue?: object }} [out] Optional reusable output pair.
   * @returns {{ filtered: object, residue: object, timeMs: number }}
   */
  filter(input, params = {}, out = null) {
    return this._impl.filter(input, params, out);
  }

  /**
   * Fast GPU preview directly to a 2D canvas.
   * Supports modes: 'image' | 'residue' | 'compose' | 'split' | 'split-residue'.
   * Returns a Promise that resolves once the target canvas is updated.
   */
  preview(targetCanvas, options) {
    return this._impl.preview(targetCanvas, options);
  }

  /** Release a GPU image handle created by createImage() or filter(). */
  destroyImage(tex) {
    if (this._impl) this._impl.destroyImage(tex);
  }

  /** Release all GPU resources owned by this instance. */
  dispose() {
    if (this._impl) {
      this._impl.dispose();
      this._impl = null;
      this._backendName = null;
    }
  }
}

export default AxSVF;
