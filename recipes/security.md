# 模型 IP 保护

> 边缘部署最容易"被抠走模型"。本文档覆盖**实用级**保护手段。
> 注意：100% 防破解不存在；目标是**抬高破解成本**，让对手不值得花精力。

---

## 1. 威胁模型

需要先明确**防的是谁**：

| 威胁等级 | 攻击者 | 典型手段 | 防护重点 |
|---|---|---|---|
| L1 普通用户 | 拷贝 SD 卡看文件 | `cp /sdcard/*.kmodel` | 文件加密 |
| L2 软件工程师 | gdb 抓内存 / 静态分析 | objdump、IDA、frida | 内存擦除 + 反调试 |
| L3 逆向团队 | 拆 NPU 抓 trace / 硬件 logic 分析 | JTAG / DPA | 硬件 SE / TEE |
| L4 国家级 | 几乎无解 | — | 接受现实，只防 L1-L2 |

绝大多数商业场景只需做到 L2，**不要为 L3+ 过度投入**。

---

## 2. 文件级加密（防 L1）

最基础：模型文件不要明文放 SD 卡 / `/opt/`。

### 2.1 AES 加密 + 板端解密
PC 侧打包：
```python
from cryptography.fernet import Fernet
key = Fernet.generate_key()           # 存到板端 secure storage
cipher = Fernet(key)
encrypted = cipher.encrypt(open("yolo11n.rknn", "rb").read())
open("yolo11n.rknn.enc", "wb").write(encrypted)
```

板端解密（内存 only，不落盘）：
```python
from cryptography.fernet import Fernet
key = open("/var/secrets/model.key", "rb").read()
data = Fernet(key).decrypt(open("yolo11n.rknn.enc", "rb").read())

from rknnlite.api import RKNNLite
rknn = RKNNLite()
# 大多数 SDK 支持从内存 bytes 加载（rknn-toolkit2 ≥ 2.0 支持 load_rknn(memory)）
rknn.load_rknn(data)
```

| 平台 | 内存加载支持 |
|---|---|
| K230 nncase | ✅ `kpu.load_kmodel(buffer)` |
| MaixCAM MaixPy | ⚠️ 部分版本仅 `load_from_file` |
| RK3588 rknnlite | ✅ `load_rknn(memory=True)` |
| Jetson TensorRT | ✅ `runtime.deserialize_cuda_engine(bytes)` |

### 2.2 密钥放哪？
- **绝对不要**写在 Python 代码里（反汇编一眼看穿）
- 板端文件系统 `chmod 600`（弱保护）
- ⭐ **设备唯一序列号派生密钥**（每台板子不同 key）
- ⭐ Jetson 用 **NVIDIA TEE**（Trusty）：https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/SD/Security/SecureBoot.html
- ⭐ RK3588 用 **Rockchip RK PMA TEE**
- K230 / MaixCAM 暂无可用 TEE，只能软加密

---

## 3. 授权绑定（License 机制）

把模型与"某台具体板子"绑定，拷到别的板子无法运行。

### 3.1 用硬件序列号派生密钥
```python
# 板端
import hashlib, subprocess
# 1) 取唯一序列号（每平台不同）
serial = open("/proc/cpuinfo").read()     # RK3588 / Jetson
# 或 K230: 读 OTP；MaixCAM: maix.sys.machine_id()

# 2) 派生密钥
key = hashlib.sha256(serial.encode() + b"secret_salt").digest()[:32]
# 3) 用 key 解密模型
```

### 3.2 License 服务器在线激活
```
板端首次启动 → 上传 serial → 服务器签发 license token →
   板端验证 token → 用 token 派生模型解密 key
```

签名建议用 Ed25519（短而快）。

### 3.3 离线 License 文件
```
license.json:
{
  "device_serial": "RK3588-XXXX",
  "expires_at": "2027-12-31",
  "feature_flags": ["yolo11", "face_recognition"],
  "signature": "...(私钥签名)..."
}
```
板端用公钥验签。

---

## 4. 反调试 / 反 dump

### 4.1 防 gdb attach
Linux 板上设：
```bash
# 不允许非 root attach 进程
echo 2 > /proc/sys/kernel/yama/ptrace_scope
```

进程内调用 `prctl(PR_SET_DUMPABLE, 0)` 禁止 core dump。

### 4.2 解密后立即清零
```python
import ctypes
data = decrypt(...)
rknn.load_rknn(data)
# 清零内存（best effort）
ctypes.memset(id(data), 0, len(data))
del data
```

注意：Python GC 不保证立即释放，关键数据用 `numpy.zeros()` + 手动覆盖更可靠。

---

## 5. 模型混淆（弱保护，仅增加破解成本）

### 5.1 输出层重命名
导出 ONNX 时把输出节点名 `output0` 改成无意义字符串。攻击者用 Netron 看时少了语义提示。

### 5.2 切分模型
把模型分前后两段，前段在 NPU、后段在 CPU 用自定义算子。Netron 看不到完整结构。

### 5.3 加假数据 dummy 输出
在模型末尾接一个 dummy branch，让攻击者误以为是真输出。**实际效果有限**，不建议依赖。

---

## 6. 平台特定 secure boot

### 6.1 Jetson Orin Nano Super
- Secure Boot + Disk Encryption
- 文档：https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/SD/Security/SecureBoot.html
- 需要在出厂烧 OEM key

### 6.2 RK3588
- Rockchip secure boot 配合 RK PMA TEE
- 文档：https://opensource.rock-chips.com/wiki_Secure_Boot

### 6.3 K230
- 内置 PUF + AES 引擎，但 CanMV 暂未暴露 API
- Linux 镜像需要二次开发

### 6.4 MaixCAM
- 算丰 SG2002 有 OTP 一次性烧写区，可放 AES key
- MaixPy v4 已封装：`maix.sys.secure_storage`

---

## 7. 推荐组合方案（90% 商业场景够用）

```
✅ 模型 AES-256 加密（PC 侧打包，板端内存解密）
✅ 密钥用设备序列号派生（无服务器依赖）
✅ ptrace_scope=2 防 gdb
✅ 推理服务以非 root 运行
✅ /etc/sysctl 禁 core dump
✅ Secure Boot（仅量产前烧）

❌ 不要：让模型文件明文存 SD 卡
❌ 不要：把密钥 hardcode 进 Python
❌ 不要：投入做 obfuscation 阻挡 L3 攻击（性价比极低）
```

---

## 8. 实施 checklist

- [ ] 出厂前每台板烧入唯一序列号
- [ ] PC 侧打包：模型 + 加密脚本 + key 派生算法
- [ ] 板端：解密 → 内存加载 → 立即清零
- [ ] systemd 服务运行用户改成 `vision`（不是 root）
- [ ] 关 SSH 默认密码登录，只允许 key
- [ ] 关串口 root login（生产）
- [ ] 启用 Secure Boot（如果支持）
- [ ] 定期轮换签名 key（License 服务器）

---

## 9. 相关上游

- Jetson 安全：https://docs.nvidia.com/jetson/archives/r36.4/DeveloperGuide/SD/Security/
- Rockchip 安全：https://opensource.rock-chips.com/wiki_Secure_Boot
- TEE 选型对比：https://www.trustonic.com/news/blog/comparing-tee-implementations/
- ARM TrustZone：https://www.arm.com/technologies/trustzone-for-cortex-a
