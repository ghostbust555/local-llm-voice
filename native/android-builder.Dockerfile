# Android builder for libllmvoice (build-android.sh): JDK, the Android command-line tools, platform and build tools, and a
# host C++ compiler (llama.cpp's Vulkan backend builds its shader generator for the build machine). The NDK and CMake are
# installed on first use into docker volumes (llmvoice-ndk, llmvoice-sdk-cmake), not baked into the image.
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive ANDROID_SDK_ROOT=/opt/android-sdk ANDROID_HOME=/opt/android-sdk
ENV PATH=$PATH:/opt/android-sdk/cmdline-tools/latest/bin:/opt/android-sdk/platform-tools
RUN apt-get update -q && apt-get install -y -q --no-install-recommends wget unzip git ca-certificates openjdk-17-jdk-headless g++ \
    && rm -rf /var/lib/apt/lists/*
ARG CMDLINE_TOOLS_VERSION="11076708"
RUN wget -q "https://dl.google.com/android/repository/commandlinetools-linux-${CMDLINE_TOOLS_VERSION}_latest.zip" -O /tmp/ct.zip \
    && mkdir -p /opt/android-sdk/cmdline-tools && unzip -q /tmp/ct.zip -d /opt/android-sdk/cmdline-tools \
    && mv /opt/android-sdk/cmdline-tools/cmdline-tools /opt/android-sdk/cmdline-tools/latest && rm /tmp/ct.zip
RUN yes | sdkmanager --licenses >/dev/null && sdkmanager "platform-tools" "platforms;android-36" "build-tools;36.0.0" >/dev/null
WORKDIR /native
