# Berkeley Humanoid Lite — Sim2Real 모터 파라미터 도출 방법

작성일: 2026-11-25
근거: 이 저장소(`Sogang_Humanoid_Project/Berkeley-Humanoid-Lite`)의 코드와 설정 파일만 사용. 업스트림 논문 등 외부 자료는 확인하지 않음.
경로는 모두 `Berkeley-Humanoid-Lite/` 기준.

---

## 1. 개요

Berkeley Humanoid Lite는 sim과 real에서 **같은 관절 PD 게인(kp=20 Nm/rad, kd=2 Nm·s/rad)과 같은 토크 한계(6 Nm)** 를 쓰는 방식으로 sim2real 간극을 줄인다. 정책은 목표 관절각만 출력하고, 실제 토크는 sim에서는 물리엔진의 PD가, real에서는 모터 펌웨어(Recoil)의 위치 PD 루프가 만든다.

파라미터는 세 층으로 나뉜다.

1. **펌웨어 층 (모터 드라이버 플래시)**: 감속비, 전류 루프 게인, 토크 상수, 필터 계수. 모터 하나하나에 한 번 써 두는 값이다.
2. **정책 층 (`configs/*.yaml`)**: kp, kd, effort limit, 기본 자세, 제어 주기. 학습과 배포가 공유하며, 실행할 때마다 C 컨트롤러가 모터에 덮어쓴다.
3. **시뮬레이션 층 (Isaac Lab / MuJoCo)**: stiffness, damping, armature, friction과 도메인 랜덤화 범위. 펌웨어에서 모델링하지 않은 오차를 흡수한다.

```
                    ┌──────────────────────────────────────┐
                    │ 정책 YAML (configs/*.yaml)            │
                    │ kp 20 · kd 2 · 토크 한계 6 Nm · 25 Hz │
                    └──────────────────┬───────────────────┘
           ┌───────────────────────────┼───────────────────────────┐
           ▼                           ▼                           ▼
┌─────────────────────┐   ┌─────────────────────┐   ┌─────────────────────┐
│ Isaac Lab 학습      │   │ MuJoCo sim2sim      │   │ 실물 C 컨트롤러      │
│ ImplicitActuator PD │   │ Python 명시적 PD    │   │ 시작 시 YAML 게인을 │
│ kp·kd ×0.8–1.2 랜덤 │   │ armature 0.005      │   │ 모터에 덮어씀        │
└─────────────────────┘   └─────────────────────┘   └──────────┬──────────┘
                                                               ▼
                          ┌─────────────────────┐   ┌─────────────────────┐
                          │ 모터 플래시 설정(1회)│──▶│ Recoil 모터 펌웨어   │
                          │ 감속비 -15 · 전류 PI │   │ 위치 PD → 토크 필터 │
                          │ 토크 필터 100 Hz    │   │ → FOC 전류 PI       │
                          └─────────────────────┘   └─────────────────────┘
```

학습, sim2sim, 실물은 모두 같은 YAML 게인을 쓰고, 실물에서는 미리 플래시에 저장한 전류·필터 설정 위에서 동작한다.

---

## 2. 액추에이터 하드웨어와 모터 사양

모든 관절은 감속비 15:1 사이클로이드 액추에이터이고, 토크 상수로 보면 모터는 두 종류다. 값은 각 모터 플래시에서 읽어 저장한 `source/berkeley_humanoid_lite_lowlevel/robot_configuration.backup.json`(펌웨어 0x20250226) 기준.

| 구분 | 관절 | 토크 상수 (Nm/A, 모터축) | 극쌍 수 | 감속비 | 전류 한계 (A) | 엔코더 CPR |
| --- | --- | --- | --- | --- | --- | --- |
| A형 | 고관절 roll/yaw/pitch, 무릎, 어깨 pitch | 0.0919 | 14 | -15 | 20 | 4096 |
| B형 | 발목 pitch/roll, 어깨 roll/yaw, 팔꿈치, 손목 | 0.1176 | 14 | -15 | 20 | 4096 |

- 감속비의 부호(-15)는 모터 회전 방향과 출력축 방향을 맞추는 값이다.
- 엔코더는 모터축에만 있다. 그래서 전원을 켤 때마다 관절 영점을 다시 캘리브레이션해야 한다(5절).
- 출력축 연속 토크를 단순 계산하면 A형은 0.0919 × 15 × 20 A ≈ 27.6 Nm이다. 하지만 실제 운용에서는 토크 한계를 6 Nm(다리)로 훨씬 낮게 걸어서, 전류 한계보다 이 토크 한계가 먼저 작동한다.
- 단일 모터 설정 파일 `motor_configuration.json`(device_id 3)도 B형 값(0.1176 Nm/A)을 갖고 있다.

---

## 3. 저수준 펌웨어 제어 구조와 게인

모터 드라이버는 **위치 PD 루프 → 토크 필터 → FOC 전류 PI 루프**의 계층 구조다. 상위 PC는 CAN(1 Mbps)으로 목표 위치만 보내고(`transmit_pdo_2`, 속도 목표는 0), 토크 계산은 모두 드라이버 안에서 일어난다.

### 3.1 전류 루프 게인: 모터 R, L과 목표 대역폭으로 계산

`recoil/core.py`의 `set_current_bandwidth()`는 모터 상저항 R, 상인덕턴스 L, 목표 대역폭 f_bw로 PI 게인을 정한다. 극점-영점 상쇄(pole-zero cancellation) 설계다.

```
K_p,i = 2π · f_bw · L
K_i,i = R / L
```

| 모터 | i_kp | i_ki (= R/L, 1/s) | 전기 시상수 L/R |
| --- | --- | --- | --- |
| A형 (고관절·무릎) | 0.1021 | 5803 | 약 172 µs |
| B형 (발목·어깨) | 0.2670 | 7286 | 약 137 µs |
| B형 (손목) | 0.2090 | 1724 | 약 580 µs |

저장된 값에는 R, L, f_bw가 남아 있지 않다. 따라서 어떤 대역폭을 썼는지는 역산할 수 없다(7절).

### 3.2 필터 계수: 대역폭에서 1차 저역통과 계수로 변환

세 필터 모두 같은 식으로 대역폭을 EMA 계수 α로 바꾼다. f_s는 해당 루프의 갱신 주파수다(`set_torque_bandwidth()`, `set_encoder_velocity_bandwidth()`, `set_bus_voltage_bandwidth()`).

```
α = 1 − exp(−2π · f_bw / f_s)
```

| 필터 | 저장된 α | 갱신 주파수 f_s (코드 기본값) | 역산한 대역폭 |
| --- | --- | --- | --- |
| 토크 필터 (torque_filter_alpha) | 0.2696 | 2 kHz (위치 루프) | 100 Hz |
| 엔코더 속도 필터 | 0.7154 | 10 kHz | 2 kHz |
| 버스 전압 필터 | 0.2696 | 10 kHz | 500 Hz |

### 3.3 위치 PD 게인: 플래시 값은 배포 시 덮어쓰임

플래시에는 다리 kp=20, kd(velocity_kp)=2, 토크 한계 6 Nm가, 팔에는 kp=50, kd=2, 토크 한계 1~2 Nm가 저장되어 있다. 하지만 배포용 C 컨트롤러(`source/berkeley_humanoid_lite_lowlevel/csrc/real_humanoid.cpp`)는 시작할 때 정책 YAML의 `joint_kp`, `joint_kd`, `effort_limits`를 읽어 모든 모터에 다시 쓴다. 그래서 실제로 동작하는 게인은 플래시 값이 아니라 학습에 쓴 값이다. 그 결과 모터 출력 토크는 아래와 같다.

```
τ = clip( kp · (q* − q) + kd · (0 − q̇),  −τ_max,  τ_max )
```

이 식은 MuJoCo sim2sim의 `MujocoSimulator._apply_actions()`와 Isaac Lab의 ImplicitActuator가 계산하는 식과 같다.

---

## 4. 시뮬레이션 액추에이터 모델

학습(Isaac Lab)은 모터를 따로 모델링하지 않고, 물리엔진 안의 이상적인 PD(ImplicitActuator)에 armature를 더해 로터 관성을 흉내 낸다. 전류 루프, 토크 필터, CAN 지연은 모델에 없고 도메인 랜덤화(5절)로 흡수한다.

| 항목 | Isaac Lab 학습 (`berkeley_humanoid_lite.py`) | MuJoCo sim2sim (`berkeley_humanoid_lite_biped.xml` + 정책 YAML) |
| --- | --- | --- |
| PD 구현 | ImplicitActuator (물리엔진 내부) | 파이썬에서 명시적 토크 계산 후 motor에 입력 |
| stiffness kp (Nm/rad) | 다리·발목 20, 팔 10 | 20 |
| damping kd (Nm·s/rad) | 2 | 2 |
| 토크 한계 (Nm) | 다리·발목 6, 팔 4 | 6 (YAML effort_limits), MJCF forcerange ±20 |
| 속도 한계 (rad/s) | 10 | 없음 |
| armature (kg·m²) | 고관절·무릎 0.007, 발목·팔 0.002 | 전 관절 0.005 |
| 관절 마찰 | 설정 안 함 (USD에 변환된 값 유지, 확인 필요) | frictionloss 0.1 Nm |
| 물리 / 정책 주기 | 200 Hz (dt 0.005) / 25 Hz (decimation 8) | 2 kHz (dt 0.0005) / 25 Hz |
| 관절 가동 범위 | URDF 범위 × 0.9 (soft limit) | MJCF range 그대로 |

- armature는 로터 관성에 감속비 제곱을 곱한 반사 관성이다. 0.007을 15²로 나누면 로터 관성은 약 3.1×10⁻⁵ kg·m², 0.002는 약 8.9×10⁻⁶ kg·m²이다(역산값).
- 학습과 MuJoCo의 armature, 마찰이 서로 다르다. MuJoCo에서 돌려 보는 sim2sim 단계 자체가 이 차이에 대한 강건성 검사 역할을 한다.
- Onshape에서 URDF/MJCF를 뽑을 때 기본값(URDF max_effort 20, max_velocity 15, friction 0.1 / MJCF forcerange 20)이 들어간다. 학습 때는 Isaac Lab 액추에이터 설정이 effort, velocity, stiffness, damping, armature를 덮어쓴다.

---

## 5. 파라미터 도출 방법론

이 코드베이스는 모터 파라미터를 **실측, 공식 계산, 수동 선정** 세 가지 방법으로 얻는다. 남은 오차는 도메인 랜덤화로 덮는다. 토크-전류 곡선, 관절 마찰, 지연 같은 액추에이터 시스템 식별(SysID) 스크립트나 데이터는 저장소에 없다.

| 파라미터 | 방법 | 도구 / 위치 |
| --- | --- | --- |
| 전기각 오프셋 (flux_offset) | 실측: 모터가 정해진 순서대로 스스로 돌며 측정 | `scripts/motor/calibrate_electrical_offset.py` (CALIBRATION 모드, 약 20초) |
| 상 순서, 감속비 부호 | 실측 후 수동 입력 | `scripts/motor/configure_parameter.py` |
| 관절 축 방향 (±1) | 실측: 관절을 손으로 움직이며 엔코더 부호 확인 | `robot/humanoid.py`, `csrc/real_humanoid.h` (2026-11-19 측정, 업스트림과 6개 관절이 다름) |
| 관절 영점 오프셋 | 실측: 매번 전원을 켤 때 기계적 한계까지 밀어서 측정 | `scripts/calibrate_joints.py` → `calibration.yaml` |
| 전류 PI 게인 | 계산: R, L, 목표 대역폭 | `Bus.set_current_bandwidth()` |
| 토크·속도·전압 필터 α | 계산: 목표 대역폭 → EMA 계수 | `set_torque_bandwidth()` 등 |
| 위치 kp, kd, 토크 한계 | 수동 선정 후 sim과 real에 같은 값 사용 | `configs/*.yaml`, `berkeley_humanoid_lite.py` |
| armature | 출처 기록 없음 (로터 관성 × 15² 추정으로 보임) | `berkeley_humanoid_lite.py` |

(위 표의 `scripts/...`, `robot/...`, `csrc/...` 경로는 `source/berkeley_humanoid_lite_lowlevel/` 아래)

### 5.1 영점 캘리브레이션 절차

엔코더가 모터축에만 있어서 전원을 켤 때마다 출력축 절대 위치를 알 수 없다. 그래서 아래 순서로 영점을 다시 잡는다.

1. `calibrate_joints.py`를 실행한 상태에서 모든 관절을 손으로 기계적 한계까지 민다.
2. 스크립트는 관절마다 한쪽 방향의 최솟값 또는 최댓값을 계속 기록한다.
3. 기록한 값에서 설계상 한계각(`ideal_values`)을 빼서 오프셋을 구한다. 고관절 roll ±10°(좌 −, 우 +), yaw ±33.75°, pitch 56.25°, 무릎 0°, 발목 pitch −45°, 발목 roll ±15°(좌 −, 우 +).
4. 결과를 `calibration.yaml`의 `position_offsets`에 저장하고, 제어할 때 아래처럼 적용한다(d = 관절 축 방향 ±1).

```
q_joint    = d · q_motor_out − q_offset
q*_motor   = (q*_joint + q_offset) · d
```

### 5.2 새 모터를 설정하는 순서

1. `calibrate_electrical_offset.py`로 전기각 오프셋을 잡는다.
2. `configure_parameter.py`로 감속비(-15), 상 순서, 전류 대역폭, 위치 한계를 쓰고 `store_to_flash`로 저장한다.
3. `scripts/robot/write_configurations.py`로 `robot_configuration.json`의 관절별 값을 전체 모터에 한꺼번에 쓴다.
4. 전원을 켤 때마다 `calibrate_joints.py`로 영점을 잡는다.
5. 배포를 실행하면 C 컨트롤러가 정책 YAML의 kp, kd, 토크 한계를 모터에 덮어쓴다.

### 5.3 도메인 랜덤화 (biped 학습 설정)

남은 오차는 `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/locomotion/velocity/config/biped/env_cfg.py`의 랜덤화 범위로 흡수한다.

| 대상 | 범위 | 시점 | 흡수하려는 sim2real 오차 |
| --- | --- | --- | --- |
| kp, kd 배율 | ×0.8 ~ ×1.2 | 시작 시 | 토크 상수 편차, 전류 루프 추종 오차 |
| 기본 관절 자세 | ±0.05 rad | 시작 시 | 영점 캘리브레이션 오차 |
| 몸통 질량 | -1 ~ +2 kg | 시작 시 | 배터리, 배선 등 CAD에 없는 질량 |
| 지면 마찰 (정·동) | 0.4 ~ 1.2 | 시작 시 | 바닥 재질 |
| 몸통 외력 / 외부 토크 | ±2 N / ±2 Nm | 리셋 시 | 외란 |
| 초기 관절 자세 배율 | ×0.5 ~ ×1.5 | 리셋 시 | 시작 자세 차이 |
| 관측 노이즈: 각속도 / 중력 / 관절각 / 관절속도 | ±0.3 / ±0.05 / ±0.05 / ±2.0 | 매 스텝 | IMU, 엔코더 노이즈 |

주기적으로 몸을 미는 랜덤화(push_robot)는 주석 처리되어 꺼져 있다. 마찰, 지연, armature를 랜덤화하는 항목도 없다.

---

## 6. 배포 단계 설정과 sim-real 대응표

핵심 게인(kp, kd)은 네 환경에서 모두 같다. 다만 토크 한계, armature, 제어 주기는 환경마다 다르고, 이 차이가 sim2real 실패의 첫 점검 대상이다.

| 파라미터 (다리) | Isaac Lab 학습 | MuJoCo sim2sim | 실물 C 컨트롤러 | 실물 Python (`humanoid.py`) |
| --- | --- | --- | --- | --- |
| kp (Nm/rad) | 20 | 20 | 20 (YAML에서 읽음) | 20 (코드에 직접 적힘) |
| kd (Nm·s/rad) | 2 | 2 | 2 (YAML) | 2 (코드에 직접 적힘) |
| 토크 한계 (Nm) | 6 | 6 | 6 (YAML) | **4** |
| 속도 한계 (rad/s) | 10 | 없음 | 펌웨어 velocity_limit 20 | 펌웨어 velocity_limit 20 |
| armature (kg·m²) | 0.007 / 0.002 | 0.005 | 실제 로터 | 실제 로터 |
| 정책 주기 | 25 Hz | 25 Hz | 25 Hz (policy_dt 0.04) | 25 Hz |
| PD 갱신 주기 | 200 Hz | 2 kHz | 펌웨어 내부 루프 | 펌웨어 내부 루프 |
| 기본 자세 hip/knee/ankle pitch (rad) | -0.2 / 0.4 / -0.3 | 같음 | 같음 | 같음 |

- 파이썬 경로(`humanoid.py`)는 토크 한계를 4 Nm로 고정해 두었다. 학습한 6 Nm보다 작아서, 크게 버티는 동작에서 토크가 포화될 수 있다. C 컨트롤러처럼 YAML에서 읽도록 맞추는 것을 권한다.
- 펌웨어 velocity_limit 20이 모터축 기준인지 출력축 기준인지는 코드만으로는 확인되지 않는다.
- 정책 YAML(`configs/policy_*.yaml`)은 학습 설정과 값을 맞춰 두는 단일 기준(single source of truth) 역할을 한다. 게인을 바꾸려면 Isaac Lab 액추에이터 설정과 YAML을 함께 바꾸고 다시 학습해야 한다.

---

## 7. 참고 파일과 확인이 필요한 사항

### 7.1 참고 파일

| 파일 | 내용 |
| --- | --- |
| `source/berkeley_humanoid_lite_assets/berkeley_humanoid_lite_assets/robots/berkeley_humanoid_lite.py` | Isaac Lab 액추에이터: stiffness, damping, effort, armature |
| `source/berkeley_humanoid_lite/berkeley_humanoid_lite/tasks/locomotion/velocity/config/biped/env_cfg.py` | 도메인 랜덤화, 관측 노이즈, decimation |
| `configs/policy_*.yaml` | 배포용 kp, kd, effort limit, 기본 자세, 주기 |
| `source/berkeley_humanoid_lite_assets/data/mjcf/berkeley_humanoid_lite_biped.xml` | MuJoCo armature, frictionloss, forcerange, 관절 범위 |
| `source/berkeley_humanoid_lite_lowlevel/robot_configuration.backup.json` | 관절별 펌웨어 파라미터 전체 |
| `source/berkeley_humanoid_lite_lowlevel/berkeley_humanoid_lite_lowlevel/recoil/core.py` | 전류 게인·필터 계산식 |
| `source/berkeley_humanoid_lite_lowlevel/csrc/real_humanoid.cpp` | YAML 게인을 모터에 쓰는 배포 컨트롤러 |
| `source/berkeley_humanoid_lite_lowlevel/berkeley_humanoid_lite_lowlevel/robot/humanoid.py` | Python 배포 경로 (kp/kd/토크 한계 하드코딩, 관절 축 방향) |
| `source/berkeley_humanoid_lite_lowlevel/scripts/calibrate_joints.py`, `calibration.yaml` | 관절 영점 캘리브레이션 |
| `source/berkeley_humanoid_lite_lowlevel/scripts/motor/*.py` | 모터 단위 설정, 전기각 캘리브레이션 |
| `source/berkeley_humanoid_lite_lowlevel/scripts/robot/write_configurations.py` | 관절별 설정을 전체 모터에 일괄 기록 |

### 7.2 확인이 필요한 사항

- [ ] 모터 상저항 R, 인덕턴스 L, 전류 루프 목표 대역폭의 측정값과 출처 (저장소에는 계산 결과인 i_kp, i_ki만 있음)
- [ ] armature 0.007 / 0.002의 근거 (로터 관성 측정값인지 CAD 추정값인지), 그리고 MuJoCo 0.005와 다른 이유
- [ ] kp=20, kd=2를 고른 근거 (코드에는 게인 튜닝이나 SysID 기록이 없음)
- [ ] 펌웨어 velocity_limit과 torque_limit이 모터축 기준인지 출력축 기준인지
- [ ] Isaac Lab 학습에서 URDF friction 0.1이 USD를 거쳐 실제로 적용되는지
- [ ] Python 배포 경로의 토크 한계 4 Nm를 6 Nm로 맞출지 여부
