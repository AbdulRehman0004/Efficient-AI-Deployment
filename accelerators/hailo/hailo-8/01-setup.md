# Hailo-8 Setup Guide

## Overview

The Hailo-8 AI processor is a purpose-built edge AI accelerator that delivers up to 26 TOPS of performance. This guide will walk you through the initial setup process.

## Prerequisites

- Linux-based system (Ubuntu 20.04/22.04 recommended)
- Python 3.8 or higher
- Hailo-8 development board or integrated module
- USB connection (for development boards)

## Installation Steps

### 1. Install HailoRT

HailoRT is the runtime library for Hailo accelerators.

```bash
# Download the HailoRT package from Hailo's developer zone
wget https://hailo.ai/developer-zone/hailort-package

# Install dependencies
sudo apt-get update
sudo apt-get install -y cmake build-essential

# Install HailoRT
sudo dpkg -i hailort_*.deb
```

### 2. Verify Installation

```bash
# Check HailoRT version
hailortcli fw-control identify

# List available devices
hailortcli scan
```

### 3. Install Python Bindings

```bash
pip install hailo-platform
```

## Hardware Setup

### Development Board Connection

1. Connect the Hailo-8 board via USB
2. Verify device enumeration:
   ```bash
   lsusb | grep Hailo
   ```
3. Set appropriate permissions:
   ```bash
   sudo usermod -a -G hailo $USER
   ```

### Driver Configuration

```bash
# Load the Hailo PCIe driver (if using PCIe)
sudo modprobe hailo_pci

# Verify driver is loaded
lsmod | grep hailo
```

## Validation

Run a simple test to verify your setup:

```python
from hailo_platform import HEF, Device

# Initialize device
with Device() as device:
    print(f"Device info: {device.get_chip_info()}")
```

## Troubleshooting

### Device Not Detected

- Check USB cable and connection
- Verify device power supply
- Check kernel logs: `dmesg | grep -i hailo`

### Permission Issues

- Ensure user is in the `hailo` group
- Log out and log back in after group changes
- Check udev rules in `/etc/udev/rules.d/`

## Next Steps

- Proceed to [Model Conversion](02-model-conversion.md)
- Explore [Optimization Tips](03-optimization-tips.md)
- Check out [Examples](examples/)

## Resources

- [Hailo Developer Zone](https://hailo.ai/developer-zone/)
- [HailoRT Documentation](https://hailo.ai/docs/hailort/)
- [Community Forum](https://community.hailo.ai/)
