#!/bin/bash
# Install IB Gateway stack on EC2 (ARM64).
# Idempotent: safe to run multiple times. Each Gateway, IBC and JDK version is
# installed side by side, so an upgrade leaves the previous version for rollback.
# Usage: bash infra/ec2/install_ibkr_gateway.sh

set -e

REPO_DIR="/home/ec2-user/Homeguard"
IBC_VERSION="3.24.2"
JDK_VERSION="25.0.5.0.3+5"
GATEWAY_MAJOR="1050"
JAVA_HOME_PATH="/usr/lib/jvm/bellsoft-java25-full.aarch64"
GATEWAY_DIR="/home/ec2-user/ibgateway-${GATEWAY_MAJOR}"
IBC_DIR="/opt/ibc-${IBC_VERSION}"

echo "[1/6] Installing system dependencies..."
sudo yum install -y xorg-x11-server-Xvfb gettext libXi libXtst alsa-lib

echo "[2/6] Installing Bellsoft Liberica JDK 25 (aarch64 Full)..."
# Gateway 10.48+ targets Java 25 and its installer rejects any other major version.
if [ ! -x "${JAVA_HOME_PATH}/bin/java" ]; then
    cd /tmp
    wget -q "https://github.com/bell-sw/Liberica/releases/download/${JDK_VERSION}/bellsoft-jdk${JDK_VERSION}-linux-aarch64-full.rpm"
    sudo rpm -ivh "bellsoft-jdk${JDK_VERSION}-linux-aarch64-full.rpm"
fi

echo "[3/6] Installing IB Gateway (stable) into ${GATEWAY_DIR}..."
if [ ! -d "${GATEWAY_DIR}" ]; then
    mkdir -p /home/ec2-user/tmp
    cd /home/ec2-user/tmp
    wget -q -O ibgateway-stable.sh https://download2.interactivebrokers.com/installers/ibgateway/stable-standalone/ibgateway-stable-standalone-linux-x64.sh
    # The installer bundles an x64 JRE; skip it and use the ARM64 JDK instead.
    TMPDIR=/home/ec2-user/tmp INSTALL4J_DISABLE_BUNDLED_JRE=true INSTALL4J_JAVA_HOME_OVERRIDE="${JAVA_HOME_PATH}" \
        bash ibgateway-stable.sh -q -dir "${GATEWAY_DIR}"
    grep -q "IB Gateway ${GATEWAY_MAJOR:0:2}.${GATEWAY_MAJOR:2}" "${GATEWAY_DIR}/.install4j/i4jparams.conf" \
        || { echo "[-] Stable channel is no longer ${GATEWAY_MAJOR}; update GATEWAY_MAJOR and the systemd unit"; exit 1; }
fi
# IBC looks for the Gateway under <tws-path>/ibgateway/<major>.
mkdir -p /home/ec2-user/Jts/ibgateway
ln -sfn "${GATEWAY_DIR}" "/home/ec2-user/Jts/ibgateway/${GATEWAY_MAJOR}"

echo "[4/6] Installing IBC ${IBC_VERSION} into ${IBC_DIR}..."
if [ ! -f "${IBC_DIR}/version" ]; then
    cd /tmp
    wget -q "https://github.com/IbcAlpha/IBC/releases/download/${IBC_VERSION}/IBCLinux-${IBC_VERSION}.zip"
    sudo mkdir -p "${IBC_DIR}"
    sudo unzip -o "IBCLinux-${IBC_VERSION}.zip" -d "${IBC_DIR}"
    sudo chmod +x "${IBC_DIR}"/*.sh "${IBC_DIR}"/scripts/*.sh
    echo "${IBC_VERSION}" | sudo tee "${IBC_DIR}/version" > /dev/null
fi

echo "[5/6] Installing systemd services..."
sudo cp "${REPO_DIR}/infra/ec2/services/homeguard-xvfb.service" /etc/systemd/system/
sudo cp "${REPO_DIR}/infra/ec2/services/homeguard-gateway.service" /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable homeguard-xvfb homeguard-gateway

echo "[6/6] Adding 2FA reminder to crontab..."
# IB forces weekly restart on Sunday. Remind to approve 2FA.
(crontab -l 2>/dev/null | grep -v "ibkr-2fa-reminder"; echo "0 8 * * 0 echo 'IB Gateway needs 2FA approval after weekly restart' | logger -t ibkr-2fa") | crontab -

echo ""
echo "[+] IB Gateway ${GATEWAY_MAJOR} stack installed (IBC ${IBC_VERSION}, JDK ${JDK_VERSION})."
echo ""
echo "    Configure credentials in .env:"
echo "      IBKR_USERNAME, IBKR_PASSWORD, IBKR_TRADING_MODE, IBKR_GATEWAY_PORT"
echo ""
echo "    Start:"
echo "      sudo systemctl start homeguard-xvfb"
echo "      sudo systemctl start homeguard-gateway"
echo ""
echo "    Verify:"
echo "      journalctl -u homeguard-gateway -f"
echo ""
echo "    First start requires 2FA approval on IB Key mobile app."
