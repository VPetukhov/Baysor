FROM ubuntu:24.04 AS build

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    lsb-release \
    wget \
    && wget https://packages.apache.org/artifactory/arrow/$(lsb_release --id --short | tr 'A-Z' 'a-z')/apache-arrow-apt-source-latest-$(lsb_release --codename --short).deb \
    && apt-get install -y --no-install-recommends ./apache-arrow-apt-source-latest-$(lsb_release --codename --short).deb \
    && rm -f ./apache-arrow-apt-source-latest-$(lsb_release --codename --short).deb \
    && apt-get update && apt-get install -y --no-install-recommends \
       build-essential \
       cmake \
       ninja-build \
       pkg-config \
       git \
       libeigen3-dev \
       libspdlog-dev \
       libcgal-dev \
       libarrow-dev \
       libparquet-dev \
       libhdf5-dev \
       nlohmann-json3-dev \
       libtiff-dev \
       libopenjp2-7-dev \
       libblosc2-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN cmake -S . -B build -GNinja -DBAYSOR_WITH_TESTS=OFF
RUN cmake --build build --target baysor -j"$(nproc)"
RUN ldd /src/build/baysor \
    | awk '$2 == "=>" && $3 ~ /^\// {print $3} $1 ~ /^\// {print $1}' \
    > /tmp/baysor-runtime-libraries.txt \
    && xargs -r -n1 readlink -f < /tmp/baysor-runtime-libraries.txt > /tmp/baysor-runtime-real-libraries.txt \
    && xargs -r dpkg-query -S < /tmp/baysor-runtime-real-libraries.txt > /tmp/baysor-runtime-owners.txt \
    && cut -d: -f1 /tmp/baysor-runtime-owners.txt | sort -u > /tmp/baysor-runtime-packages.txt \
    && rm -f /tmp/baysor-runtime-libraries.txt /tmp/baysor-runtime-real-libraries.txt /tmp/baysor-runtime-owners.txt

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

COPY --from=build /tmp/baysor-runtime-packages.txt /tmp/baysor-runtime-packages.txt

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    lsb-release \
    wget \
    && wget https://packages.apache.org/artifactory/arrow/$(lsb_release --id --short | tr 'A-Z' 'a-z')/apache-arrow-apt-source-latest-$(lsb_release --codename --short).deb \
    && apt-get install -y --no-install-recommends ./apache-arrow-apt-source-latest-$(lsb_release --codename --short).deb \
    && rm -f ./apache-arrow-apt-source-latest-$(lsb_release --codename --short).deb \
    && apt-get update \
    && xargs -r apt-get install -y --no-install-recommends < /tmp/baysor-runtime-packages.txt \
    && apt-get purge -y --auto-remove lsb-release wget apache-arrow-apt-source \
    && rm -rf /var/lib/apt/lists/* /tmp/baysor-runtime-packages.txt

COPY --from=build /src/build/baysor /usr/local/bin/baysor

ENTRYPOINT ["/usr/local/bin/baysor"]
