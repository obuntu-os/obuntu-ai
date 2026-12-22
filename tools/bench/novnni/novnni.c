/* Hide AVX-VNNI and AVX-512 from a program, to see how it behaves on an older x86 CPU at native speed.
 *
 *   gcc -O2 -shared -fPIC -o novnni.so novnni.c && LD_PRELOAD=$PWD/novnni.so python3 bench.py
 *
 * Why: without VNNI, ONNX Runtime's AVX2 int8 kernels add pairs of products in 16 bits, which saturates with 8-bit
 * weights. A model can score well on a new laptop and badly on an old one. Linux x86-64 with CPUID faulting only
 * (Intel since Ivy Bridge); elsewhere it prints a message and exits, so a run never looks valid when it is not. */
#define _GNU_SOURCE
#include <asm/prctl.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>

static void faulting(int on) { syscall(SYS_arch_prctl, ARCH_SET_CPUID, on ? 0 : 1); }

static void on_segv(int sig, siginfo_t *info, void *ctx) {
    greg_t *r = ((ucontext_t *)ctx)->uc_mcontext.gregs;
    const unsigned char *ip = (const unsigned char *)r[REG_RIP];
    if (info->si_code != SI_KERNEL || ip[0] != 0x0f || ip[1] != 0xa2) { /* a real crash */
        signal(sig, SIG_DFL);
        return;
    }
    unsigned leaf = (unsigned)r[REG_RAX], sub = (unsigned)r[REG_RCX], a, b, c, d;
    faulting(0);
    __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(leaf), "c"(sub));
    faulting(1);
    if (leaf == 7 && sub == 0) {
        b &= ~((1u << 16) | (1u << 17) | (1u << 21) | (1u << 28) | (1u << 30) | (1u << 31)); /* AVX-512 F DQ IFMA CD BW VL */
        c &= ~((1u << 1) | (1u << 6) | (1u << 11) | (1u << 12) | (1u << 14));               /* VBMI VBMI2 VNNI BITALG VPOPCNTDQ */
        d &= ~((1u << 22) | (1u << 24) | (1u << 25));                                       /* AMX */
    }
    if (leaf == 7 && sub == 1) {
        a &= ~((1u << 4) | (1u << 5));   /* AVX-VNNI, AVX512-BF16 */
        d &= ~((1u << 4) | (1u << 10));  /* AVX-VNNI-INT8, AVX-VNNI-INT16 */
    }
    r[REG_RAX] = a, r[REG_RBX] = b, r[REG_RCX] = c, r[REG_RDX] = d;
    r[REG_RIP] += 2;
}

__attribute__((constructor)) static void start(void) {
    struct sigaction s;
    memset(&s, 0, sizeof s);
    s.sa_sigaction = on_segv;
    s.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigaction(SIGSEGV, &s, NULL);
    if (syscall(SYS_arch_prctl, ARCH_SET_CPUID, 0)) {
        static const char m[] = "novnni: this CPU or kernel cannot trap CPUID\n";
        if (write(2, m, sizeof m - 1)) {}
        _exit(97);
    }
}
