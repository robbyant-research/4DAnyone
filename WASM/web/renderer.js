// WebGL2 splatting that follows the official CUDA path (gsplat projection and
// rasterisation as called from fdanyone/reconstruction/rasterizer.py):
// time-conditioned position and opacity, perspective-projected covariance with
// the same 0.3 px dilation, alpha = min(0.999, opacity * exp(-power)) with the
// 1/255 cutoff, and spherical-harmonic colour from the camera direction.

const DATA_WIDTH = 2048;
const SH_WIDTH = 4096;
const SH_TERMS = 15;

const VERTEX = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
layout(location = 0) in uint aIndex;
uniform sampler2D uT0, uT1, uT2, uT3, uDc, uSh;
uniform int uShDegree;
uniform float uTime, uNear, uFar;
uniform vec3 uRow0, uRow1, uRow2, uTranslation, uEye;
uniform vec2 uFocal, uCenter, uViewport;
out vec2 vOffset;
out vec3 vConic;
out vec4 vColor;

vec3 sh(int k) { return texelFetch(uSh, ivec2(k % ${SH_WIDTH}, k / ${SH_WIDTH}), 0).rgb; }

void main() {
  gl_Position = vec4(0.0, 0.0, 2.0, 1.0); // outside the clip volume: culled
  int i = int(aIndex);
  ivec2 uv = ivec2(i % ${DATA_WIDTH}, i / ${DATA_WIDTH});
  vec4 a = texelFetch(uT0, uv, 0), b = texelFetch(uT1, uv, 0);
  vec4 c = texelFetch(uT2, uv, 0), d = texelFetch(uT3, uv, 0);

  float dt = uTime - a.w;
  float opacity = d.z * exp(b.w * dt * dt);
  if (opacity < 1.0 / 255.0) return;
  vec3 p = a.xyz + b.xyz * dt;
  vec3 cam = vec3(dot(uRow0, p), dot(uRow1, p), dot(uRow2, p)) + uTranslation;
  if (cam.z < uNear || cam.z > uFar) return;

  // Rows of J R, with the same off-axis clamp as gsplat's pinhole projection.
  float iz = 1.0 / cam.z;
  vec2 margin = 0.15 * uViewport / uFocal;
  vec2 high = (uViewport - uCenter) / uFocal + margin, low = uCenter / uFocal + margin;
  vec2 t = cam.z * min(high, max(-low, cam.xy * iz));
  vec3 m0 = uFocal.x * iz * (uRow0 - t.x * iz * uRow2);
  vec3 m1 = uFocal.y * iz * (uRow1 - t.y * iz * uRow2);
  vec3 s0 = vec3(c.x * m0.x + c.y * m0.y + c.z * m0.z, c.y * m0.x + c.w * m0.y + d.x * m0.z, c.z * m0.x + d.x * m0.y + d.y * m0.z);
  vec3 s1 = vec3(c.x * m1.x + c.y * m1.y + c.z * m1.z, c.y * m1.x + c.w * m1.y + d.x * m1.z, c.z * m1.x + d.x * m1.y + d.y * m1.z);
  float xx = dot(m0, s0) + 0.3, xy = dot(m0, s1), yy = dot(m1, s1) + 0.3;
  float det = xx * yy - xy * xy;
  if (det <= 0.0) return;
  vConic = vec3(yy, -xy, xx) / det;

  // Quad along the ellipse axes, only as large as the 1/255 alpha cutoff needs.
  float mid = 0.5 * (xx + yy), spread = sqrt(max(mid * mid - det, 0.0));
  float major = mid + spread, minor = max(mid - spread, 1e-4);
  vec2 axis = abs(xy) > 1e-6 ? normalize(vec2(xy, major - xx)) : (xx >= yy ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  float extent = sqrt(2.0 * log(255.0 * min(opacity, 0.999)));
  vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
  vOffset = extent * (corner.x * sqrt(major) * axis + corner.y * sqrt(minor) * vec2(-axis.y, axis.x));

  vec3 color = 0.28209479177387814 * texelFetch(uDc, uv, 0).rgb;
  if (uShDegree > 0) {
    vec3 n = normalize(p - uEye);
    float x = n.x, y = n.y, z = n.z;
    int k = i * ${SH_TERMS};
    color += 0.4886025119029199 * (-y * sh(k) + z * sh(k + 1) - x * sh(k + 2));
    if (uShDegree > 1) {
      color += 1.0925484305920792 * x * y * sh(k + 3) - 1.0925484305920792 * y * z * sh(k + 4)
        + 0.31539156525252005 * (2.0 * z * z - x * x - y * y) * sh(k + 5)
        - 1.0925484305920792 * x * z * sh(k + 6) + 0.5462742152960396 * (x * x - y * y) * sh(k + 7);
      if (uShDegree > 2) {
        color += -0.5900435899266435 * y * (3.0 * x * x - y * y) * sh(k + 8)
          + 2.890611442640554 * x * y * z * sh(k + 9)
          - 0.4570457994644658 * y * (4.0 * z * z - x * x - y * y) * sh(k + 10)
          + 0.3731763325901154 * z * (2.0 * z * z - 3.0 * x * x - 3.0 * y * y) * sh(k + 11)
          - 0.4570457994644658 * x * (4.0 * z * z - x * x - y * y) * sh(k + 12)
          + 1.445305721320277 * z * (x * x - y * y) * sh(k + 13)
          - 0.5900435899266435 * x * (x * x - 3.0 * y * y) * sh(k + 14);
      }
    }
  }
  vColor = vec4(clamp(color + 0.5, 0.0, 1.0), opacity);

  vec2 pixel = uFocal * cam.xy * iz + uCenter + vOffset;
  gl_Position = vec4(pixel.x / uViewport.x * 2.0 - 1.0, 1.0 - pixel.y / uViewport.y * 2.0, 0.0, 1.0);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
in vec2 vOffset;
in vec3 vConic;
in vec4 vColor;
out vec4 color;
void main() {
  float power = 0.5 * (vConic.x * vOffset.x * vOffset.x + vConic.z * vOffset.y * vOffset.y) + vConic.y * vOffset.x * vOffset.y;
  if (power < 0.0) discard;
  float alpha = min(0.999, vColor.a * exp(-power));
  if (alpha < 1.0 / 255.0) discard;
  color = vec4(vColor.rgb * alpha, alpha); // premultiplied, composited back to front
}`;

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
  return shader;
}

export const dataSize = (count) => ({ width: DATA_WIDTH, height: Math.ceil(count / DATA_WIDTH) });

export class Renderer {
  constructor(canvas) {
    const gl = (this.gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false, stencil: false }));
    if (!gl) throw new Error("WebGL2 is not available in this browser");
    this.canvas = canvas;
    const program = (this.program = gl.createProgram());
    gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX));
    gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    this.uniforms = {};
    for (let i = 0; i < gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS); i++) {
      const { name } = gl.getActiveUniform(program, i);
      this.uniforms[name] = gl.getUniformLocation(program, name);
    }
    this.textures = {};
    ["uT0", "uT1", "uT2", "uT3", "uDc", "uSh"].forEach((name, unit) => {
      const texture = (this.textures[name] = gl.createTexture());
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      for (const key of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, key, gl.NEAREST);
      for (const key of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, key, gl.CLAMP_TO_EDGE);
      gl.uniform1i(this.uniforms[name], unit);
    });
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.unit = { uT0: 0, uT1: 1, uT2: 2, uT3: 3, uDc: 4, uSh: 5 };
    // Until a model provides them, colour lookups read a single black texel.
    this.#upload("uSh", gl.RGB16F, gl.RGB, gl.HALF_FLOAT, 1, 3, new Uint16Array(3));

    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    this.indexBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.indexBuffer);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(0, 1);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this.active = 0;
    this.capacity = 0;
    this.shDegree = 0;
    this.maxShDegree = 0;
  }

  // Upload `data` as a width-wide texture, padding the final partial row.
  #upload(name, internal, format, type, width, channels, data) {
    const { gl } = this;
    const texels = data.length / channels;
    const height = Math.max(1, Math.ceil(texels / width));
    gl.activeTexture(gl.TEXTURE0 + this.unit[name]);
    gl.bindTexture(gl.TEXTURE_2D, this.textures[name]);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, format, type, null);
    const rows = Math.floor(texels / width);
    if (rows) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, rows, format, type, data, 0);
    const rest = texels - rows * width;
    if (rest) {
      const last = new data.constructor(width * channels);
      last.set(data.subarray(rows * width * channels));
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, rows, width, 1, format, type, last, 0);
    }
  }

  /** tables: four Float32Array RGBA tables from the core; dc: half-float bits, three per Gaussian. */
  setModel(tables, dc) {
    const { gl } = this;
    tables.forEach((table, i) => this.#upload(`uT${i}`, gl.RGBA32F, gl.RGBA, gl.FLOAT, DATA_WIDTH, 4, table));
    this.#upload("uDc", gl.RGB16F, gl.RGB, gl.HALF_FLOAT, DATA_WIDTH, 3, dc);
    this.#upload("uSh", gl.RGB16F, gl.RGB, gl.HALF_FLOAT, 1, 3, new Uint16Array(3));
    this.active = 0;
    this.shDegree = this.maxShDegree = 0;
  }

  /** sh: half-float bits, 15 RGB terms per Gaussian. Returns false when the GPU cannot hold it. */
  setHarmonics(sh, degree) {
    const { gl } = this;
    if (Math.ceil(sh.length / 3 / SH_WIDTH) > gl.getParameter(gl.MAX_TEXTURE_SIZE)) return false;
    while (gl.getError() !== gl.NO_ERROR); // only this upload's outcome matters below
    this.#upload("uSh", gl.RGB16F, gl.RGB, gl.HALF_FLOAT, SH_WIDTH, 3, sh);
    if (gl.getError() !== gl.NO_ERROR) {
      this.#upload("uSh", gl.RGB16F, gl.RGB, gl.HALF_FLOAT, 1, 3, new Uint16Array(3));
      return false;
    }
    this.shDegree = this.maxShDegree = degree;
    return true;
  }

  setOrder(indices) {
    const { gl } = this;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.indexBuffer);
    if (indices.length > this.capacity) {
      this.capacity = Math.ceil(indices.length * 1.25);
      gl.bufferData(gl.ARRAY_BUFFER, this.capacity * 4, gl.DYNAMIC_DRAW);
    }
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, indices);
    this.active = indices.length;
  }

  draw(view, time, near, far, background) {
    const { gl, uniforms: u, canvas } = this;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(background, background, background, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!this.active) return;
    gl.uniform1f(u.uTime, time);
    gl.uniform1f(u.uNear, near);
    gl.uniform1f(u.uFar, far);
    gl.uniform1i(u.uShDegree, Math.min(this.shDegree, this.maxShDegree));
    gl.uniform3fv(u.uRow0, view.rows[0]);
    gl.uniform3fv(u.uRow1, view.rows[1]);
    gl.uniform3fv(u.uRow2, view.rows[2]);
    gl.uniform3fv(u.uTranslation, view.translation);
    gl.uniform3fv(u.uEye, view.position);
    gl.uniform2fv(u.uFocal, view.focal);
    gl.uniform2fv(u.uCenter, view.center);
    gl.uniform2f(u.uViewport, canvas.width, canvas.height);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.active);
  }
}
