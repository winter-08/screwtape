//! Pure-Rust zero-dependency analytic SDF HUD & Tray rasterizer (HiDPI 2x premultiplied RGBA8).
//! Minimal Glass capsule + Copperplate brass nib + Molten Pinch & Wax Bloom center seal + Cassette tray icon.

use crate::error::{Error, Result};
use crate::platform::HudState;

pub const HUD_PT_W: usize = 184;
pub const HUD_PT_H: usize = 48;
pub const HUD_PX_W: usize = HUD_PT_W * 2;
pub const HUD_PX_H: usize = HUD_PT_H * 2;
pub const TRAY_PT_W: usize = 20;
pub const TRAY_PT_H: usize = 16;
pub const TRAY_PX_W: usize = TRAY_PT_W * 2;
pub const TRAY_PX_H: usize = TRAY_PT_H * 2;

const PILL_W: f32 = 352.0;
const PILL_H: f32 = 68.0;
const TRACE_N: usize = 256;
const TRACE_HZ: f32 = 120.0;
const TRACE_STEP: f32 = 1.0 / TRACE_HZ;
const TRACE_X0: f32 = 32.0;
const TRACE_X1: f32 = 284.0;
const NIB_COS: f32 = 0.838_670_6;
const NIB_SIN: f32 = -0.544_639_05;

struct Canvas<'a> {
    w: usize,
    h: usize,
    sx: f32,
    sy: f32,
    out: &'a mut [u8],
}
#[derive(Clone, Copy)]
struct SealParams {
    k: f32,
    is_done: bool,
    done_t: f32,
    exit_t: f32,
    exit_a: f32,
}

#[inline(always)]
fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}
#[inline(always)]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
#[inline(always)]
fn fast_len(dx: f32, dy: f32) -> f32 {
    (dx * dx + dy * dy).sqrt()
}
#[inline(always)]
fn px_range(lo: f32, hi: f32, scale: f32, max: usize) -> std::ops::Range<usize> {
    let a = ((lo * scale).floor() as isize).clamp(0, max as isize) as usize;
    let b = ((hi * scale).ceil() as isize).clamp(0, max as isize) as usize;
    a..b
}
#[inline(always)]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp01((x - e0) / (e1 - e0));
    t * t * (3.0 - 2.0 * t)
}
#[inline(always)]
fn ease_in_out(t: f32) -> f32 {
    let x = clamp01(t);
    if x < 0.5 {
        4.0 * x * x * x
    } else {
        1.0 - (-2.0 * x + 2.0).powi(3) * 0.5
    }
}
#[inline(always)]
fn ease_out_back(t: f32, s: f32) -> f32 {
    let x = clamp01(t) - 1.0;
    1.0 + (s + 1.0) * x * x * x + s * x * x
}

#[inline(always)]
fn pill_sdf(x: f32, y: f32, cx: f32, cy: f32, pw: f32, ph: f32) -> f32 {
    let rad = (ph * 0.5).min(pw * 0.5).max(1.0);
    let hx = (pw * 0.5 - rad).max(0.0);
    let (qx, qy) = (((x - cx).abs() - hx).max(0.0), y - cy);
    if qx == 0.0 {
        qy.abs() - rad
    } else {
        fast_len(qx, qy) - rad
    }
}

#[inline(always)]
fn rrect_sdf(px: f32, py: f32, cx: f32, cy: f32, hw: f32, hh: f32, r: f32) -> f32 {
    let (qx, qy) = ((px - cx).abs() - hw + r, (py - cy).abs() - hh + r);
    fast_len(qx.max(0.0), qy.max(0.0)) + qx.max(qy).min(0.0) - r
}

#[inline(always)]
fn seg_sdf(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let (pax, pay, bax, bay) = (px - ax, py - ay, bx - ax, by - ay);
    let h = clamp01((pax * bax + pay * bay) / (bax * bax + bay * bay).max(1e-6));
    fast_len(pax - bax * h, pay - bay * h)
}

#[inline(always)]
fn blend_premul(px: &mut [u8], sr: f32, sg: f32, sb: f32, sa: f32) {
    if sa <= 0.001 {
        return;
    }
    let (a, inv) = (sa.min(1.0), 1.0 - sa.min(1.0));
    px[0] = (sr * a + f32::from(px[0]) * inv + 0.5).min(255.0) as u8;
    px[1] = (sg * a + f32::from(px[1]) * inv + 0.5).min(255.0) as u8;
    px[2] = (sb * a + f32::from(px[2]) * inv + 0.5).min(255.0) as u8;
    px[3] = (255.0 * a + f32::from(px[3]) * inv + 0.5).min(255.0) as u8;
}

pub struct HudAnimator {
    state: HudState,
    time: f32,
    state_time: f32,
    target_level: f32,
    env: f32,
    phase: f32,
    pen_y: f32,
    prev_pen_y: f32,
    live_w: f32,
    pressure: f32,
    sample_acc: f32,
    nib_lift: f32,
    pinch: f32,
    seal_t: f32,
    trace_y: [f32; TRACE_N],
    trace_w: [f32; TRACE_N],
    head: usize,
    cache_dims: (usize, usize),
    capsule_cache: Vec<u8>,
}
impl Default for HudAnimator {
    fn default() -> Self {
        Self::new()
    }
}

impl HudAnimator {
    pub fn new() -> Self {
        let mid = HUD_PX_H as f32 * 0.5 - 2.0;
        Self {
            state: HudState::Hidden,
            time: 0.0,
            state_time: 0.0,
            target_level: 0.0,
            env: 0.0,
            phase: 0.0,
            pen_y: mid,
            prev_pen_y: mid,
            live_w: 0.85,
            pressure: 0.0,
            sample_acc: 0.0,
            nib_lift: 0.0,
            pinch: 0.0,
            seal_t: 0.0,
            trace_y: [mid; TRACE_N],
            trace_w: [0.0; TRACE_N],
            head: 0,
            cache_dims: (0, 0),
            capsule_cache: Vec::new(),
        }
    }

    pub fn set_state(&mut self, state: HudState) {
        if self.state == state {
            return;
        }
        let prev = self.state;
        self.state = state;
        self.state_time = 0.0;
        if state == HudState::Listening && matches!(prev, HudState::Hidden | HudState::Done) {
            let mid = HUD_PX_H as f32 * 0.5 - 2.0;
            (self.pen_y, self.prev_pen_y, self.live_w, self.env, self.pressure) = (mid, mid, 0.85, 0.0, 0.0);
            (self.sample_acc, self.nib_lift, self.pinch, self.seal_t, self.head) = (0.0, 0.0, 0.0, 0.0, 0);
            self.trace_y.fill(mid);
            self.trace_w.fill(0.0);
        } else if state == HudState::Hidden {
            (self.target_level, self.env, self.pinch, self.seal_t) = (0.0, 0.0, 0.0, 0.0);
        }
    }

    #[inline]
    pub fn set_level(&mut self, rms: f32) {
        self.target_level = (rms.max(0.0) * 7.5).min(1.0).powf(0.62);
    }

    pub fn tick(&mut self, dt_secs: f32) {
        let dt = dt_secs.clamp(0.0, 0.05);
        self.time += dt;
        self.state_time += dt;
        if self.state == HudState::Hidden {
            return;
        }

        let target = if self.state == HudState::Listening {
            self.target_level
        } else {
            0.0
        };
        self.env += (target - self.env) * (1.0 - (-dt * if target > self.env { 14.0 } else { 5.5 }).exp());
        let lift_t = if self.state == HudState::Listening { 0.0 } else { 1.0 };
        self.nib_lift += (lift_t - self.nib_lift) * (1.0 - (-dt * 16.0).exp());

        if matches!(self.state, HudState::Transcribing | HudState::Done) {
            self.pinch = (self.pinch + dt / 0.19).min(1.0);
            if self.state == HudState::Done && self.pinch >= 0.999 {
                self.seal_t += dt;
            }
        } else {
            self.pinch = (self.pinch - dt / 0.14).max(0.0);
            self.seal_t = 0.0;
        }

        if self.state == HudState::Listening && dt > 0.0 {
            self.sample_acc += dt;
            let mut steps = 0;
            while self.sample_acc >= TRACE_STEP && steps < 8 {
                self.sample_acc -= TRACE_STEP;
                steps += 1;
                self.prev_pen_y = self.pen_y;
                self.advance_pen(TRACE_STEP);
                self.head = (self.head + 1) % TRACE_N;
                (self.trace_y[self.head], self.trace_w[self.head]) = (self.pen_y, self.live_w);
            }
            self.sample_acc = self.sample_acc.min(TRACE_STEP);
        }
    }

    fn advance_pen(&mut self, dt: f32) {
        self.phase += dt * (4.0 + 12.8 * self.env);
        let cy = HUD_PX_H as f32 * 0.5;
        let calm = cy - 2.0 + 1.45 * (self.time * 2.2).sin();
        let wave =
            0.62 * self.phase.sin() + 0.30 * (self.phase * 1.73 + 0.8).sin() + 0.16 * (self.phase * 2.61 + 1.9).cos();
        let speech_y = (cy + wave * (3.0 + 18.0 * self.env)).clamp(cy - 21.0, cy + 21.0);
        let blend = smoothstep(0.02, 0.14, self.env);
        let prev_y = self.pen_y;
        self.pen_y += (lerp(calm, speech_y, blend) - self.pen_y) * (1.0 - (-dt * 26.0).exp());
        let down = clamp01(((self.pen_y - prev_y) / (dt * 60.0)) * 0.44);
        let raw_p = clamp01(down * 0.78 + self.env * 0.42 * down.sqrt());
        self.pressure += (raw_p - self.pressure) * (1.0 - (-dt * 22.0).exp());
        self.live_w = lerp(0.85, 0.95 + 3.4 * self.pressure, blend);
    }

    fn ensure_capsule_cache(&mut self, w: usize, h: usize) {
        if self.cache_dims == (w, h) && self.capsule_cache.len() == w * h * 4 {
            return;
        }
        self.capsule_cache.resize(w * h * 4, 0);
        self.capsule_cache.fill(0);
        let mut canvas = Canvas {
            w,
            h,
            sx: w as f32 / HUD_PX_W as f32,
            sy: h as f32 / HUD_PX_H as f32,
            out: &mut self.capsule_cache,
        };
        draw_glass_pill(&mut canvas, PILL_W, PILL_H, 1.0, false);
        self.cache_dims = (w, h);
    }

    #[optimize(speed)]
    pub fn render_frame(&mut self, width: usize, height: usize, buf: &mut [u8]) {
        let need = width.saturating_mul(height).saturating_mul(4);
        if width == 0 || height == 0 || buf.len() < need {
            return;
        }
        let out = &mut buf[..need];
        if self.state == HudState::Hidden {
            out.fill(0);
            return;
        }
        let (sx, sy) = (width as f32 / HUD_PX_W as f32, height as f32 / HUD_PX_H as f32);

        if self.state == HudState::Listening && self.pinch < 0.005 {
            self.ensure_capsule_cache(width, height);
            out.copy_from_slice(&self.capsule_cache);
            let mut canvas = Canvas {
                w: width,
                h: height,
                sx,
                sy,
                out,
            };
            self.draw_ink_trace(&mut canvas, PILL_W, PILL_H, 1.0);
            self.draw_brass_nib(&mut canvas, PILL_W, PILL_H);
            return;
        }

        out.fill(0);
        let k = ease_in_out(self.pinch);
        let (pw, ph) = (
            lerp(PILL_W, PILL_H * 0.94, k),
            PILL_H + (k * std::f32::consts::PI).sin() * 8.0,
        );
        let bloom_active = self.state == HudState::Done && self.pinch >= 0.999;
        let done_t = if bloom_active { self.seal_t } else { 0.0 };
        let exit_t = if bloom_active {
            clamp01((done_t - 0.80) / 0.24)
        } else {
            0.0
        };
        let exit_a = 1.0 - smoothstep(0.0, 1.0, exit_t);

        let mut canvas = Canvas {
            w: width,
            h: height,
            sx,
            sy,
            out,
        };
        let pill_a = if bloom_active {
            (1.0 - smoothstep(0.0, 0.14, done_t)) * exit_a
        } else {
            1.0
        };
        if pill_a > 0.004 {
            draw_glass_pill(&mut canvas, pw, ph, pill_a, true);
            let ink_a = (1.0 - k * 1.55).max(0.0) * pill_a;
            if ink_a > 0.004 {
                self.draw_ink_trace(&mut canvas, pw, ph, ink_a);
            }
            if self.nib_lift < 0.99 {
                self.draw_brass_nib(&mut canvas, pw, ph);
            }
        }
        self.draw_molten_seal(
            &mut canvas,
            SealParams {
                k,
                is_done: bloom_active,
                done_t,
                exit_t,
                exit_a,
            },
        );
    }

    #[optimize(speed)]
    fn draw_ink_trace(&self, c: &mut Canvas<'_>, pw: f32, ph: f32, global_a: f32) {
        let (cx, cy, span) = (
            HUD_PX_W as f32 * 0.5,
            HUD_PX_H as f32 * 0.5,
            (TRACE_X1 - TRACE_X0).max(1.0),
        );
        let sub = if self.state == HudState::Listening {
            clamp01(self.sample_acc * TRACE_HZ)
        } else {
            0.0
        };
        let dx_per_step = span / (TRACE_N - 1) as f32;
        for x in px_range(TRACE_X0, TRACE_X1, c.sx, c.w) {
            let u = clamp01(((x as f32 + 0.5) / c.sx - TRACE_X0) / span);
            let f_idx = u * (TRACE_N - 1) as f32 + sub;
            let (yc, hw, dy_step) = if f_idx < (TRACE_N - 1) as f32 {
                let i0 = (f_idx as usize).min(TRACE_N - 2);
                let (frac, r0, r1) = (
                    f_idx - i0 as f32,
                    (self.head + 1 + i0) % TRACE_N,
                    (self.head + 2 + i0) % TRACE_N,
                );
                (
                    lerp(self.trace_y[r0], self.trace_y[r1], frac),
                    lerp(self.trace_w[r0], self.trace_w[r1], frac),
                    self.trace_y[r1] - self.trace_y[r0],
                )
            } else {
                let (frac, y0, w0) = (
                    clamp01(f_idx - (TRACE_N - 1) as f32),
                    self.trace_y[self.head],
                    self.trace_w[self.head],
                );
                (lerp(y0, self.pen_y, frac), lerp(w0, self.live_w, frac), self.pen_y - y0)
            };
            let fade = smoothstep(0.0, 0.22, u) * global_a;
            if hw <= 0.05 || fade <= 0.004 {
                continue;
            }
            let inv_slope = (1.0 + (dy_step / dx_per_step).powi(2)).sqrt().recip();
            let dry = (1.0 - u).powf(0.78);
            let (cr, cg, cb) = (lerp(250.0, 168.0, dry), lerp(244.0, 128.0, dry), lerp(234.0, 96.0, dry));
            let pad = hw / inv_slope + 2.0;
            let ux = (x as f32 + 0.5) / c.sx;
            for y in px_range(yc - pad, yc + pad, c.sy, c.h) {
                let uy = (y as f32 + 0.5) / c.sy;
                let cov = smoothstep(0.85, -0.65, (uy - yc).abs() * inv_slope - hw);
                if cov <= 0.001 {
                    continue;
                }
                let mask = smoothstep(0.5, -1.2, pill_sdf(ux, uy, cx, cy, pw, ph));
                let idx = (y * c.w + x) * 4;
                blend_premul(&mut c.out[idx..idx + 4], cr, cg, cb, cov * fade * mask);
            }
        }
    }

    #[optimize(speed)]
    fn draw_brass_nib(&self, c: &mut Canvas<'_>, pw: f32, ph: f32) {
        let (cx, cy, lift) = (HUD_PX_W as f32 * 0.5, HUD_PX_H as f32 * 0.5, self.nib_lift);
        let sub = if self.state == HudState::Listening {
            clamp01(self.sample_acc * TRACE_HZ)
        } else {
            1.0
        };
        let (alpha, nx, ny) = (
            (1.0 - lift).powf(1.4),
            TRACE_X1 + 14.0 * lift,
            lerp(self.prev_pen_y, self.pen_y, sub) - 16.0 * lift,
        );
        let xs = px_range(nx - 6.0, nx + 40.0, c.sx, c.w);
        for y in px_range(ny - 30.0, ny + 12.0, c.sy, c.h) {
            let (uy, row) = ((y as f32 + 0.5) / c.sy, y * c.w * 4);
            let dy = uy - ny;
            for x in xs.clone() {
                let ux = (x as f32 + 0.5) / c.sx;
                let dx = ux - nx;
                let (lx, ly) = (dx * NIB_COS + dy * NIB_SIN, -dx * NIB_SIN + dy * NIB_COS);
                if !(-1.5..=36.5).contains(&lx) || ly.abs() > 10.5 {
                    continue;
                }
                let hw = if lx <= 20.0 {
                    0.55 + 7.55 * clamp01(lx / 20.0).powf(0.82)
                } else {
                    8.1 - 2.8 * smoothstep(20.0, 35.0, lx)
                };
                let cov = smoothstep(0.75, -0.65, (ly.abs() - hw).max(-lx).max(lx - 35.0));
                if cov <= 0.001 {
                    continue;
                }
                let a = cov * alpha * smoothstep(0.5, -1.2, pill_sdf(ux, uy, cx, cy, pw, ph));
                if a <= 0.001 {
                    continue;
                }
                let ridge = clamp01(0.52 - ly / (hw.max(1.0) * 1.35)) * (1.0 - 0.24 * clamp01(lx / 35.0));
                let spec = smoothstep(2.4, 0.0, (ly + hw * 0.34).abs()) * 0.28;
                let (mut r, mut g, mut b) = (
                    lerp(158.0, 240.0, ridge) + 15.0 * spec,
                    lerp(110.0, 204.0, ridge) + 28.0 * spec,
                    lerp(46.0, 132.0, ridge) + 42.0 * spec,
                );
                if lx < 16.0 {
                    let slit_hw = (0.42 + 1.55 * self.pressure) * (1.0 - clamp01(lx / 15.6) * 0.72);
                    let ink = (smoothstep(slit_hw + 0.55, slit_hw - 0.45, ly.abs()) * smoothstep(16.0, 14.2, lx))
                        .max(smoothstep(5.0, 0.5, lx) * 0.65);
                    (r, g, b) = (lerp(r, 250.0, ink), lerp(g, 244.0, ink), lerp(b, 234.0, ink));
                }
                let vent = smoothstep(0.65, -0.55, fast_len(lx - 15.8, ly) - 2.15) * 0.94;
                if vent > 0.001 {
                    (r, g, b) = (lerp(r, 18.0, vent), lerp(g, 13.0, vent), lerp(b, 12.0, vent));
                }
                blend_premul(
                    &mut c.out[row + x * 4..row + x * 4 + 4],
                    r.min(255.0),
                    g.min(255.0),
                    b.min(255.0),
                    a,
                );
            }
        }
    }

    /// Concept 02 — Molten Pinch & Wax Bloom centered at `(HUD_PX_W/2, HUD_PX_H/2)`.
    #[optimize(speed)]
    fn draw_molten_seal(&self, c: &mut Canvas<'_>, sp: SealParams) {
        let (scx, scy) = (HUD_PX_W as f32 * 0.5, HUD_PX_H as f32 * 0.5);
        let (base_r, scallop, orbit_a, halo_r, halo_a, check_p, sheen_u) = if sp.is_done {
            let r = lerp(21.0, 31.5, ease_out_back(sp.done_t / 0.25, 1.35)) * lerp(1.0, 0.85, sp.exit_t);
            let hu = clamp01(sp.done_t / 0.42);
            let cp = 1.0 - (1.0 - clamp01((sp.done_t - 0.10) / 0.19)).powi(3);
            (
                r,
                smoothstep(0.0, 0.22, sp.done_t),
                0.0,
                r * (1.02 + hu * 0.34),
                (1.0 - hu).powf(1.5) * 0.78 * sp.exit_a,
                cp,
                (sp.done_t - 0.24) / 0.42,
            )
        } else {
            let r = lerp(5.0, 21.5, sp.k) * (1.0 + 0.03 * (self.time * 6.5).sin());
            (r, 0.0, sp.k * 0.82, 0.0, 0.0, 0.0, -2.0)
        };
        let orbit_r = base_r + 6.0;
        let bound = (base_r * 1.18 + 6.0)
            .max(halo_r + 3.0)
            .max(if orbit_a > 0.01 { orbit_r + 3.5 } else { 0.0 });
        let (bound_sq, inv_base_r, inv_s) = (
            bound * bound,
            base_r.max(1.0).recip(),
            (base_r / 31.5).max(0.25).recip(),
        );
        let (orb_ang, has_sheen, sheen_pos) = (
            self.time * 10.0,
            (0.0..=1.2).contains(&sheen_u),
            (sheen_u - 0.5) * base_r * 2.4,
        );
        let wax_alpha_scale = if sp.is_done { sp.exit_a } else { sp.k };
        let (p1x, p1y, p2x, p2y, p3x, p3y) = (-9.5f32, 0.6f32, -1.9f32, 8.2f32, 10.7f32, -6.9f32);
        let (s1, s2) = (clamp01(check_p / 0.42), clamp01((check_p - 0.42) / 0.58));
        let ((e1x, e1y), (e2x, e2y)) = (
            (lerp(p1x, p2x, s1), lerp(p1y, p2y, s1)),
            (lerp(p2x, p3x, s2), lerp(p2y, p3y, s2)),
        );

        let xs = px_range(scx - bound, scx + bound, c.sx, c.w);
        for y in px_range(scy - bound, scy + bound, c.sy, c.h) {
            let (dy, row) = ((y as f32 + 0.5) / c.sy - scy, y * c.w * 4);
            let dy2 = dy * dy;
            for x in xs.clone() {
                let dx = (x as f32 + 0.5) / c.sx - scx;
                let r2 = dx * dx + dy2;
                if r2 > bound_sq {
                    continue;
                }
                let r = r2.sqrt();
                let px = &mut c.out[row + x * 4..row + x * 4 + 4];
                if halo_a > 0.002 {
                    blend_premul(
                        px,
                        242.0,
                        205.0,
                        126.0,
                        smoothstep(1.3, -0.7, (r - halo_r).abs() - 1.1) * halo_a,
                    );
                }
                let (need_orbit, need_scallop) = (orbit_a > 0.01 && (r - orbit_r).abs() < 2.6, scallop > 0.001);
                let theta = if need_orbit || need_scallop { dy.atan2(dx) } else { 0.0 };
                if need_orbit {
                    let da = (theta - orb_ang).rem_euclid(std::f32::consts::TAU);
                    if da < 1.85 {
                        let ac = smoothstep(1.3, -0.5, (r - orbit_r).abs() - 1.0)
                            * smoothstep(0.0, 0.25, da)
                            * smoothstep(1.85, 1.55, da);
                        blend_premul(px, 242.0, 205.0, 126.0, ac * orbit_a);
                    }
                }
                let r_lobe = if need_scallop {
                    base_r * (1.0 + (0.075 * (10.0 * theta).cos() + 0.022 * (5.0 * theta + 0.8).sin()) * scallop)
                } else {
                    base_r
                };
                let d_wax = r - r_lobe;
                if d_wax > 0.0 && d_wax < 7.0 && sp.is_done {
                    blend_premul(px, 0.0, 0.0, 0.0, (1.0 - d_wax / 7.0).powi(2) * 0.36 * sp.exit_a);
                }
                let cov = smoothstep(0.85, -0.85, d_wax) * wax_alpha_scale;
                if cov <= 0.001 {
                    continue;
                }

                let (rn, lit) = (r * inv_base_r, ((-dx * 0.65 - dy * 0.76) * inv_base_r).clamp(-1.0, 1.0));
                let lip = smoothstep(0.62, 0.80, rn) * smoothstep(1.06, 0.86, rn) * scallop;
                let hi = clamp01(
                    0.46 + 0.42 * lit + 0.28 * lip
                        - smoothstep(0.74, 0.60, rn) * 0.24 * scallop
                        - 0.48 * smoothstep(0.84, 1.06, rn),
                );
                let (mut wr, mut wg, mut wb) = if hi >= 0.5 {
                    let t = (hi - 0.5) * 2.0;
                    (lerp(174.0, 224.0, t), lerp(34.0, 68.0, t), lerp(32.0, 60.0, t))
                } else {
                    let t = hi * 2.0;
                    (lerp(102.0, 174.0, t), lerp(16.0, 34.0, t), lerp(14.0, 32.0, t))
                };
                if has_sheen && rn < 0.94 {
                    let sh = smoothstep(13.0, 0.0, (dx + dy * 0.45 - sheen_pos).abs()) * 0.24;
                    (wr, wg, wb) = (lerp(wr, 255.0, sh), lerp(wg, 244.0, sh), lerp(wb, 214.0, sh));
                }
                blend_premul(px, wr, wg, wb, cov);

                if scallop > 0.05 && (rn - 0.72).abs() < 0.09 {
                    blend_premul(
                        px,
                        244.0,
                        210.0,
                        145.0,
                        smoothstep(1.2, 0.0, (r - base_r * 0.72).abs()) * 0.34 * scallop * cov,
                    );
                }
                if check_p > 0.01 && rn < 0.72 {
                    let (lx, ly) = (dx * inv_s, dy * inv_s);
                    let mut d_chk = seg_sdf(lx, ly, p1x, p1y, e1x, e1y);
                    let mut d_sh = seg_sdf(lx, ly - 1.5, p1x, p1y, e1x, e1y);
                    if s2 > 0.0 {
                        d_chk = d_chk.min(seg_sdf(lx, ly, p2x, p2y, e2x, e2y));
                        d_sh = d_sh.min(seg_sdf(lx, ly - 1.5, p2x, p2y, e2x, e2y));
                    }
                    blend_premul(px, 74.0, 11.0, 9.0, smoothstep(1.0, -0.7, d_sh - 2.15) * 0.52 * cov);
                    blend_premul(px, 246.0, 234.0, 214.0, smoothstep(0.95, -0.75, d_chk - 2.05) * cov);
                }
            }
        }
    }
}

#[optimize(speed)]
fn draw_glass_pill(c: &mut Canvas<'_>, pw: f32, ph: f32, alpha: f32, warm_rim: bool) {
    let (cx, cy) = (HUD_PX_W as f32 * 0.5, HUD_PX_H as f32 * 0.5);
    let xs = px_range(cx - pw * 0.5 - 9.0, cx + pw * 0.5 + 9.0, c.sx, c.w);
    let (rr, rg, rb) = if warm_rim {
        (235.0, 195.0, 120.0)
    } else {
        (255.0, 244.0, 224.0)
    };
    let rim_top = if warm_rim { 0.24 } else { 0.18 };
    for y in px_range(cy - ph * 0.5 - 9.0, cy + ph * 0.5 + 9.0, c.sy, c.h) {
        let (uy, row) = ((y as f32 + 0.5) / c.sy, y * c.w * 4);
        let rim_op = lerp(rim_top, 0.06, clamp01((uy - (cy - ph * 0.5)) / ph));
        for x in xs.clone() {
            let ux = (x as f32 + 0.5) / c.sx;
            let d = pill_sdf(ux, uy, cx, cy, pw, ph);
            if d > 8.0 {
                continue;
            }
            let px = &mut c.out[row + x * 4..row + x * 4 + 4];
            if d > 0.0 {
                blend_premul(px, 0.0, 0.0, 0.0, (1.0 - d / 8.0).powi(2) * 0.30 * alpha);
            }
            if d <= 1.25 {
                blend_premul(px, 18.0, 16.0, 16.0, 0.90 * smoothstep(0.75, -0.75, d) * alpha);
                blend_premul(px, rr, rg, rb, smoothstep(1.2, 0.0, (d + 0.55).abs()) * rim_op * alpha);
            }
        }
    }
}

/// Render Concept 01 (Oxblood & Parchment Deck) 2x HiDPI (`40x32`) menu-bar cassette icon.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn render_tray_icon(state: HudState, dark_bar: bool, out: &mut [u8]) {
    let need = TRAY_PX_W * TRAY_PX_H * 4;
    if out.len() < need {
        return;
    }
    out[..need].fill(0);
    let (sr, sg, sb) = if dark_bar {
        (245.0, 245.0, 245.0)
    } else {
        (28.0, 28.0, 30.0)
    };
    let (ar, ag, ab) = if state == HudState::Listening {
        (229.0, 72.0, 77.0)
    } else {
        (217.0, 164.0, 74.0)
    };
    let (sx, sy) = (TRAY_PX_W as f32 / 22.0, TRAY_PX_H as f32 / 18.0);
    for y in 0..TRAY_PX_H {
        let (uy, row) = ((y as f32 + 0.5) / sy, y * TRAY_PX_W * 4);
        for x in 0..TRAY_PX_W {
            let ux = (x as f32 + 0.5) / sx;
            let px = &mut out[row + x * 4..row + x * 4 + 4];
            let frame = rrect_sdf(ux, uy, 11.0, 9.0, 9.75, 6.75, 2.5).abs() - 0.78;
            let r_right = (fast_len(ux - 15.25, uy - 8.25) - 2.1).abs() - 0.72;
            let bridge = seg_sdf(ux, uy, 8.85, 8.25, 13.15, 8.25) - 0.65;
            let trap = seg_sdf(ux, uy, 5.5, 15.75, 7.1, 12.6)
                .min(seg_sdf(ux, uy, 7.1, 12.6, 14.9, 12.6))
                .min(seg_sdf(ux, uy, 14.9, 12.6, 16.5, 15.75))
                - 0.68;
            blend_premul(
                px,
                sr,
                sg,
                sb,
                smoothstep(0.45, -0.35, frame.min(r_right).min(bridge).min(trap)),
            );

            let d_left = fast_len(ux - 6.75, uy - 8.25) - 2.1;
            if state == HudState::Listening {
                blend_premul(px, ar, ag, ab, smoothstep(0.45, -0.35, d_left - 0.55));
                blend_premul(
                    px,
                    ar,
                    ag,
                    ab,
                    smoothstep(0.45, -0.35, fast_len(ux - 11.0, uy - 14.2) - 1.3),
                );
            } else {
                blend_premul(px, sr, sg, sb, smoothstep(0.45, -0.35, d_left.abs() - 0.72));
                if state == HudState::Transcribing {
                    blend_premul(
                        px,
                        ar,
                        ag,
                        ab,
                        smoothstep(0.45, -0.35, seg_sdf(ux, uy, 9.0, 6.2, 13.0, 6.2) - 0.72),
                    );
                }
            }
        }
    }
}

/// Self-check verifying non-zero rendered pixels across all 3 active states, tray icon, + clean clear on `Hidden`.
pub fn self_check_hud_render() -> Result<()> {
    let chk = |ok: bool, msg: &str| if ok { Ok(()) } else { Err(Error::Other(msg.into())) };
    let mut anim = HudAnimator::new();
    let mut buf = vec![0u8; HUD_PX_W * HUD_PX_H * 4];
    anim.render_frame(0, 0, &mut []);
    anim.render_frame(HUD_PX_W, HUD_PX_H, &mut buf[..16]);

    buf.fill(77);
    anim.set_state(HudState::Hidden);
    anim.render_frame(HUD_PX_W, HUD_PX_H, &mut buf);
    chk(buf.iter().all(|&b| b == 0), "Hidden state did not clear buffer")?;

    anim.set_state(HudState::Listening);
    for i in 0..18 {
        anim.set_level(if i > 3 { 0.16 } else { 0.0 });
        anim.tick(1.0 / 60.0);
    }
    anim.render_frame(HUD_PX_W, HUD_PX_H, &mut buf);
    chk(
        buf.as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] > 200 && p[0] > 180)
            .count()
            >= 50,
        "Listening too few nib/ink px",
    )?;

    anim.set_state(HudState::Transcribing);
    for _ in 0..16 {
        anim.tick(1.0 / 60.0);
    }
    anim.render_frame(HUD_PX_W, HUD_PX_H, &mut buf);
    chk(
        buf.as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] > 180 && p[0] > 120 && p[0] > p[1].saturating_mul(2))
            .count()
            >= 200,
        "Transcribing too few wax px",
    )?;

    anim.set_state(HudState::Done);
    for _ in 0..18 {
        anim.tick(1.0 / 60.0);
    }
    anim.render_frame(HUD_PX_W, HUD_PX_H, &mut buf);
    chk(
        buf.as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] > 180 && p[0] > 200 && p[1] > 170)
            .count()
            >= 40,
        "Done too few check/halo px",
    )?;

    anim.set_state(HudState::Listening);
    chk(
        anim.trace_w.iter().all(|&w| w == 0.0),
        "Done -> Listening did not reset stale ink trace",
    )?;

    let mut tray = vec![0u8; TRAY_PX_W * TRAY_PX_H * 4];
    render_tray_icon(HudState::Listening, true, &mut tray);
    chk(
        tray.as_chunks::<4>().0.iter().filter(|p| p[3] > 150).count() >= 80,
        "Tray cassette too few px",
    )?;

    anim.set_state(HudState::Hidden);
    anim.render_frame(HUD_PX_W, HUD_PX_H, &mut buf);
    chk(buf.iter().all(|&b| b == 0), "Hidden after Done did not clear buffer")
}
