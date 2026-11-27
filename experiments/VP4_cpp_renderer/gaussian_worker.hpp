#pragma once

#include <sys/socket.h>
#include <sys/wait.h>
#include <poll.h>
#include <signal.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>

class GaussianWorker {
    int connection=-1;
    pid_t worker=-1;

    void stop() noexcept {
        if (connection>=0) close(connection);
        if (worker>0) {
            // Also interrupts a stalled worker after a protocol timeout.
            kill(worker,SIGTERM);
            while (waitpid(worker,nullptr,0)<0 && errno==EINTR) {}
        }
    }

    void send_bytes(std::span<const std::byte> data) {
        while (!data.empty()) {
            const auto n=send(connection,data.data(),data.size(),MSG_NOSIGNAL|MSG_DONTWAIT);
            if (n<0 && errno==EINTR) continue;
            if (n<0 && (errno==EAGAIN || errno==EWOULDBLOCK)) {
                wait_for(POLLOUT,10000);
                continue;
            }
            if (n<=0) throw std::runtime_error("3DGS worker stopped accepting requests");
            data=data.subspan(n);
        }
    }

    void wait_for(short events,int timeout_ms) {
        pollfd ready{connection,events,0};
        int result;
        do { result=poll(&ready,1,timeout_ms); } while (result<0 && errno==EINTR);
        if (result==0) throw std::runtime_error("3DGS worker timed out");
        if (result<0) throw std::system_error(errno,std::generic_category(),"3DGS socket poll");
    }

    void receive_bytes(std::span<std::byte> data,int timeout_ms=10000) {
        while (!data.empty()) {
            wait_for(POLLIN,timeout_ms);
            const auto n=recv(connection,data.data(),data.size(),0);
            if (n<0 && errno==EINTR) continue;
            if (n<=0) throw std::runtime_error("3DGS worker stopped. Check the Python/CUDA output in the terminal.");
            data=data.subspan(n);
        }
    }

public:
    GaussianWorker(const std::string& python,const std::string& scene,const std::string& bundle) {
        int pair[2];
        if (socketpair(AF_UNIX,SOCK_STREAM|SOCK_CLOEXEC,0,pair)<0)
            throw std::system_error(errno,std::generic_category(),"3DGS socketpair");
        worker=fork();
        if (worker<0) {
            const int error=errno;
            close(pair[0]);
            close(pair[1]);
            throw std::system_error(error,std::generic_category(),"Starting 3DGS worker");
        }
        if (worker==0) {
            close(pair[0]);
            if (dup2(pair[1],STDIN_FILENO)<0 || dup2(pair[1],STDOUT_FILENO)<0) _exit(126);
            close(pair[1]);
            execlp(python.c_str(),python.c_str(),"-m","experiments.VP5_gaussian_render.viewer_worker",
                   scene.c_str(),bundle.c_str(),static_cast<char*>(nullptr));
            _exit(127);
        }
        close(pair[1]);
        connection=pair[0];
        try {
            std::array<char,8> ready{};
            receive_bytes(std::as_writable_bytes(std::span(ready)),180000);
            if (ready!=std::array<char,8>{'V','P','5','G','P','U','0','1'})
                throw std::runtime_error("Invalid 3DGS worker handshake");
        } catch (...) {
            stop();
            throw;
        }
    }
    GaussianWorker(const GaussianWorker&)=delete;
    GaussianWorker& operator=(const GaussianWorker&)=delete;
    ~GaussianWorker() { stop(); }

    std::uint32_t render(const std::array<double,21>& camera,std::span<const int> chosen,
                         std::span<std::array<std::uint8_t,3>> rgb) {
        static_assert(sizeof(double)==8 && sizeof(int)==4 && sizeof(rgb[0])==3);
        send_bytes(std::as_bytes(std::span(camera)));
        send_bytes(std::as_bytes(chosen));
        std::uint32_t covered{};
        receive_bytes(std::as_writable_bytes(std::span(&covered,1)));
        if (covered>rgb.size()) throw std::runtime_error("Invalid 3DGS coverage count");
        receive_bytes(std::as_writable_bytes(rgb));
        return covered;
    }
};
