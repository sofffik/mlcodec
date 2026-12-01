dec_block16:                            # @dec_block16
.Lfunc_begin5:
	.cv_func_id 65
	.cv_loc	65 2 105 0                      # ./fd4_tpl.bak:105:0
.seh_proc dec_block16
# %bb.0:
	#DEBUG_VALUE: dec_block16:S <- $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdx
	#DEBUG_VALUE: dec_block16:R <- $r8
	#DEBUG_VALUE: dec_block16:X <- $r9
	push	rbp
	.seh_pushreg rbp
	push	r15
	.seh_pushreg r15
	push	r14
	.seh_pushreg r14
	push	r13
	.seh_pushreg r13
	push	r12
	.seh_pushreg r12
	push	rsi
	.seh_pushreg rsi
	push	rdi
	.seh_pushreg rdi
	push	rbx
	.seh_pushreg rbx
	sub	rsp, 968
	.seh_stackalloc 968
	lea	rbp, [rsp + 128]
	.seh_setframe rbp, 128
	vmovdqa	xmmword ptr [rbp + 816], xmm11  # 16-byte Spill
	.seh_savexmm xmm11, 944
	vmovdqa	xmmword ptr [rbp + 800], xmm10  # 16-byte Spill
	.seh_savexmm xmm10, 928
	vmovdqa	xmmword ptr [rbp + 784], xmm9   # 16-byte Spill
	.seh_savexmm xmm9, 912
	vmovdqa	xmmword ptr [rbp + 768], xmm8   # 16-byte Spill
	.seh_savexmm xmm8, 896
	vmovdqa	xmmword ptr [rbp + 752], xmm7   # 16-byte Spill
	.seh_savexmm xmm7, 880
	vmovdqa	xmmword ptr [rbp + 736], xmm6   # 16-byte Spill
	.seh_savexmm xmm6, 864
	.seh_endprologue
.Ltmp1980:
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	mov	r12, r9
	mov	qword ptr [rbp + 720], r8       # 8-byte Spill
.Ltmp1981:
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	mov	rdi, rdx
.Ltmp1982:
	#DEBUG_VALUE: dec_block16:o <- 1
	.cv_loc	65 2 106 0                      # ./fd4_tpl.bak:106:0
	movzx	eax, byte ptr [rdx]
.Ltmp1983:
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $al
	#DEBUG_VALUE: dec_block16:sym <- undef
	#DEBUG_VALUE: dec_block16:dt <- undef
	mov	byte ptr [rbp + 735], al        # 1-byte Spill
.Ltmp1984:
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	.cv_loc	65 2 107 0                      # ./fd4_tpl.bak:107:0
	test	al, al
	je	.LBB5_2
.Ltmp1985:
# %bb.1:
	#DEBUG_VALUE: dec_block16:S <- $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- $r12
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- 1
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	.cv_loc	65 2 108 0                      # ./fd4_tpl.bak:108:0
	vmovdqa	ymm0, ymmword ptr [rip + .LCPI5_0] # ymm0 = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31]
	vmovdqu	ymmword ptr [rbp + 416], ymm0
	vmovdqa	ymm1, ymmword ptr [rip + .LCPI5_1] # ymm1 = [32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63]
	vmovdqu	ymmword ptr [rbp + 448], ymm1
	vmovdqu	ymmword ptr [rbp + 480], ymm0
	vmovdqu	ymmword ptr [rbp + 512], ymm1
	vmovdqu	ymmword ptr [rbp + 544], ymm0
	vmovdqu	ymmword ptr [rbp + 576], ymm1
	vmovdqu	ymmword ptr [rbp + 608], ymm0
	vmovdqu	ymmword ptr [rbp + 640], ymm1
	mov	esi, 1
.Ltmp1986:
	.cv_loc	65 2 109 0                      # ./fd4_tpl.bak:109:0
	jmp	.LBB5_10
.Ltmp1987:
.LBB5_2:
	#DEBUG_VALUE: dec_block16:S <- $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- $r12
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- 1
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:o <- 2
	.cv_loc	65 2 107 0                      # ./fd4_tpl.bak:107:0
	movzx	eax, byte ptr [rdi + 1]
.Ltmp1988:
	#DEBUG_VALUE: ncls <- $eax
	vmovd	xmm0, eax
	vpbroadcastb	ymm0, xmm0
	vmovdqu	ymmword ptr [rbp + 640], ymm0
	vmovdqu	ymmword ptr [rbp + 608], ymm0
	vmovdqu	ymmword ptr [rbp + 576], ymm0
	vmovdqu	ymmword ptr [rbp + 544], ymm0
	vmovdqu	ymmword ptr [rbp + 512], ymm0
	vmovdqu	ymmword ptr [rbp + 480], ymm0
	vmovdqu	ymmword ptr [rbp + 448], ymm0
	vmovdqu	ymmword ptr [rbp + 416], ymm0
.Ltmp1989:
	#DEBUG_VALUE: dec_block16:j <- 0
	test	eax, eax
.Ltmp1990:
	.cv_loc	65 2 107 0                      # ./fd4_tpl.bak:107:0
	je	.LBB5_3
.Ltmp1991:
# %bb.4:
	#DEBUG_VALUE: dec_block16:S <- $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- $r12
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- 2
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: ncls <- $eax
	#DEBUG_VALUE: dec_block16:j <- 0
	cmp	al, 16
	jae	.LBB5_6
.Ltmp1992:
# %bb.5:
	#DEBUG_VALUE: dec_block16:S <- $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- $r12
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- 2
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: ncls <- $eax
	#DEBUG_VALUE: dec_block16:j <- 0
	xor	r11d, r11d
	mov	esi, 2
	jmp	.LBB5_9
.Ltmp1993:
.LBB5_3:
	#DEBUG_VALUE: dec_block16:S <- $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- $r12
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- 2
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: ncls <- $eax
	#DEBUG_VALUE: dec_block16:j <- 0
	mov	esi, 2
	jmp	.LBB5_10
.Ltmp1994:
.LBB5_6:
	#DEBUG_VALUE: dec_block16:S <- $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- $r12
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- 2
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: ncls <- $eax
	#DEBUG_VALUE: dec_block16:j <- 0
	mov	r11d, eax
	and	r11d, -16
	lea	rsi, [r11 + 2]
	xor	edx, edx
.Ltmp1995:
	.p2align	4
.LBB5_7:                                # =>This Inner Loop Header: Depth=1
	#DEBUG_VALUE: dec_block16:S <- $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- $r12
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- 2
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: ncls <- $eax
	#DEBUG_VALUE: dec_block16:j <- 0
	.cv_loc	65 2 107 0                      # ./fd4_tpl.bak:107:0
	vpmovzxbq	ymm0, dword ptr [rdi + rdx + 14] # ymm0 = mem[0],zero,zero,zero,zero,zero,zero,zero,mem[1],zero,zero,zero,zero,zero,zero,zero,mem[2],zero,zero,zero,zero,zero,zero,zero,mem[3],zero,zero,zero,zero,zero,zero,zero
	vpmovzxbq	ymm1, dword ptr [rdi + rdx + 10] # ymm1 = mem[0],zero,zero,zero,zero,zero,zero,zero,mem[1],zero,zero,zero,zero,zero,zero,zero,mem[2],zero,zero,zero,zero,zero,zero,zero,mem[3],zero,zero,zero,zero,zero,zero,zero
	vpmovzxbq	ymm2, dword ptr [rdi + rdx + 6] # ymm2 = mem[0],zero,zero,zero,zero,zero,zero,zero,mem[1],zero,zero,zero,zero,zero,zero,zero,mem[2],zero,zero,zero,zero,zero,zero,zero,mem[3],zero,zero,zero,zero,zero,zero,zero
	vpmovzxbq	ymm3, dword ptr [rdi + rdx + 2] # ymm3 = mem[0],zero,zero,zero,zero,zero,zero,zero,mem[1],zero,zero,zero,zero,zero,zero,zero,mem[2],zero,zero,zero,zero,zero,zero,zero,mem[3],zero,zero,zero,zero,zero,zero,zero
	vpextrq	r9, xmm3, 1
	vextracti128	xmm4, ymm3, 1
	vpextrq	r8, xmm4, 1
	vmovq	r10, xmm3
	mov	byte ptr [rbp + r10 + 416], dl
	lea	r10d, [rdx + 1]
	mov	byte ptr [rbp + r9 + 416], r10b
	vmovq	r9, xmm4
	lea	r10d, [rdx + 2]
	mov	byte ptr [rbp + r9 + 416], r10b
	vmovq	r9, xmm2
	lea	r10d, [rdx + 3]
	mov	byte ptr [rbp + r8 + 416], r10b
	vpextrq	r8, xmm2, 1
	vextracti128	xmm2, ymm2, 1
	lea	r10d, [rdx + 4]
	mov	byte ptr [rbp + r9 + 416], r10b
	vmovq	r9, xmm2
	lea	r10d, [rdx + 5]
	mov	byte ptr [rbp + r8 + 416], r10b
	vpextrq	r8, xmm2, 1
	lea	r10d, [rdx + 6]
	mov	byte ptr [rbp + r9 + 416], r10b
	vmovq	r9, xmm1
	lea	r10d, [rdx + 7]
	mov	byte ptr [rbp + r8 + 416], r10b
	vpextrq	r8, xmm1, 1
	vextracti128	xmm1, ymm1, 1
	lea	r10d, [rdx + 8]
	mov	byte ptr [rbp + r9 + 416], r10b
	vmovq	r9, xmm1
	lea	r10d, [rdx + 9]
	mov	byte ptr [rbp + r8 + 416], r10b
	vpextrq	r8, xmm1, 1
	lea	r10d, [rdx + 10]
	mov	byte ptr [rbp + r9 + 416], r10b
	lea	r9d, [rdx + 11]
	mov	byte ptr [rbp + r8 + 416], r9b
	vmovq	r8, xmm0
	lea	r9d, [rdx + 12]
	mov	byte ptr [rbp + r8 + 416], r9b
	vpextrq	r8, xmm0, 1
	vextracti128	xmm0, ymm0, 1
	lea	r9d, [rdx + 13]
	mov	byte ptr [rbp + r8 + 416], r9b
	vmovq	r8, xmm0
	lea	r9d, [rdx + 14]
	mov	byte ptr [rbp + r8 + 416], r9b
	vpextrq	r8, xmm0, 1
	lea	r9d, [rdx + 15]
	mov	byte ptr [rbp + r8 + 416], r9b
	add	rdx, 16
	cmp	r11, rdx
	jne	.LBB5_7
.Ltmp1996:
# %bb.8:
	#DEBUG_VALUE: dec_block16:S <- $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- $r12
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- 2
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: ncls <- $eax
	#DEBUG_VALUE: dec_block16:j <- 0
	.cv_loc	65 2 107 0                      # ./fd4_tpl.bak:107:0
	cmp	r11d, eax
	je	.LBB5_10
.Ltmp1997:
	.p2align	4
.LBB5_9:                                # =>This Inner Loop Header: Depth=1
	#DEBUG_VALUE: dec_block16:S <- $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- $r12
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: ncls <- $eax
	.cv_loc	65 2 107 0                      # ./fd4_tpl.bak:107:0
	movzx	edx, byte ptr [rdi + rsi]
.Ltmp1998:
	#DEBUG_VALUE: dec_block16:o <- $rsi
	#DEBUG_VALUE: dec_block16:j <- $r11d
	inc	rsi
.Ltmp1999:
	#DEBUG_VALUE: dec_block16:o <- $rsi
	mov	byte ptr [rbp + rdx + 416], r11b
	inc	r11d
.Ltmp2000:
	#DEBUG_VALUE: dec_block16:j <- $r11d
	.cv_loc	65 2 107 0                      # ./fd4_tpl.bak:107:0
	cmp	eax, r11d
	jne	.LBB5_9
.Ltmp2001:
.LBB5_10:
	#DEBUG_VALUE: dec_block16:S <- $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- $r12
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	.cv_loc	65 2 109 0                      # ./fd4_tpl.bak:109:0
	mov	rax, qword ptr [rcx + 2367488]
.Ltmp2002:
	#DEBUG_VALUE: dec_block16:sym <- $rax
	#DEBUG_VALUE: dec_block16:o <- $rsi
	mov	qword ptr [rbp + 704], rax      # 8-byte Spill
	movzx	eax, word ptr [rdi + rsi]
.Ltmp2003:
	#DEBUG_VALUE: dec_block16:used <- undef
	add	rsi, 2
.Ltmp2004:
	#DEBUG_VALUE: dec_block16:o <- $rsi
	mov	dword ptr [rbp + 728], eax      # 4-byte Spill
	test	eax, eax
.Ltmp2005:
	#DEBUG_VALUE: dec_block16:u <- 0
	mov	qword ptr [rbp + 688], r12      # 8-byte Spill
.Ltmp2006:
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	.cv_loc	65 2 110 0                      # ./fd4_tpl.bak:110:0
	je	.LBB5_25
.Ltmp2007:
# %bb.11:
	#DEBUG_VALUE: dec_block16:S <- $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:u <- 0
	lea	rax, [rcx + 1582080]
	mov	qword ptr [rbp + 672], rax      # 8-byte Spill
	lea	rax, [rcx + 1581060]
	mov	qword ptr [rbp + 680], rax      # 8-byte Spill
	xor	eax, eax
	mov	qword ptr [rbp + 696], rcx      # 8-byte Spill
.Ltmp2008:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	jmp	.LBB5_12
.Ltmp2009:
	.p2align	4
.LBB5_24:                               #   in Loop: Header=BB5_12 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:u <- [DW_OP_plus_uconst 712, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:s <- $r15
	.cv_loc	65 2 110 0                      # ./fd4_tpl.bak:110:0
	mov	eax, dword ptr [rbp + 712]      # 4-byte Reload
.Ltmp2010:
	inc	eax
.Ltmp2011:
	#DEBUG_VALUE: dec_block16:u <- $eax
	#DEBUG_VALUE: dec_block16:o <- $rsi
	.cv_loc	65 2 110 0                      # ./fd4_tpl.bak:110:0
	cmp	eax, dword ptr [rbp + 728]      # 4-byte Folded Reload
	mov	r12, qword ptr [rbp + 688]      # 8-byte Reload
	mov	rcx, qword ptr [rbp + 696]      # 8-byte Reload
	je	.LBB5_25
.Ltmp2012:
.LBB5_12:                               # =>This Loop Header: Depth=1
                                        #     Child Loop BB5_15 Depth 2
                                        #     Child Loop BB5_17 Depth 2
                                        #     Child Loop BB5_19 Depth 2
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:o <- $rsi
	#DEBUG_VALUE: dec_block16:u <- $eax
	#DEBUG_VALUE: cum <- 0
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 1, DW_OP_stack_value] $rsi
	.cv_loc	65 2 111 0                      # ./fd4_tpl.bak:111:0
	mov	dword ptr [rbp + 712], eax      # 4-byte Spill
.Ltmp2013:
	#DEBUG_VALUE: dec_block16:u <- [DW_OP_plus_uconst 712, DW_OP_deref] $rbp
	movzx	eax, byte ptr [rdi + rsi]
.Ltmp2014:
	#DEBUG_VALUE: k <- undef
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 3, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: d <- [DW_OP_LLVM_arg 0, DW_OP_LLVM_arg 1, DW_OP_constu 3072, DW_OP_mul, DW_OP_plus, DW_OP_stack_value] undef, undef
	#DEBUG_VALUE: dec_block16:c <- undef
	movzx	ecx, word ptr [rdi + rsi + 1]
.Ltmp2015:
	#DEBUG_VALUE: dec_block16:j <- 0
	add	rsi, 3
.Ltmp2016:
	vpxor	xmm0, xmm0, xmm0
	vmovdqu	ymmword ptr [rbp + 384], ymm0
	vmovdqu	ymmword ptr [rbp + 352], ymm0
	vmovdqu	ymmword ptr [rbp + 320], ymm0
	vmovdqu	ymmword ptr [rbp + 288], ymm0
	vmovdqu	ymmword ptr [rbp + 256], ymm0
	vmovdqu	ymmword ptr [rbp + 224], ymm0
	vmovdqu	ymmword ptr [rbp + 192], ymm0
	vmovdqu	ymmword ptr [rbp + 160], ymm0
	vmovdqu	ymmword ptr [rbp + 128], ymm0
	vmovdqu	ymmword ptr [rbp + 96], ymm0
	vmovdqu	ymmword ptr [rbp + 64], ymm0
	vmovdqu	ymmword ptr [rbp + 32], ymm0
	vmovdqu	ymmword ptr [rbp], ymm0
	vmovdqu	ymmword ptr [rbp - 32], ymm0
	vmovdqu	ymmword ptr [rbp - 64], ymm0
	vmovdqu	ymmword ptr [rbp - 96], ymm0
	test	ecx, ecx
.Ltmp2017:
	.cv_loc	65 2 112 0                      # ./fd4_tpl.bak:112:0
	je	.LBB5_18
.Ltmp2018:
# %bb.13:                               #   in Loop: Header=BB5_12 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:j <- 0
	#DEBUG_VALUE: dec_block16:u <- [DW_OP_plus_uconst 712, DW_OP_deref] $rbp
	#DEBUG_VALUE: cum <- 0
	cmp	cx, 4
	jb	.LBB5_16
.Ltmp2019:
# %bb.14:                               #   in Loop: Header=BB5_12 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:j <- 0
	#DEBUG_VALUE: dec_block16:u <- [DW_OP_plus_uconst 712, DW_OP_deref] $rbp
	#DEBUG_VALUE: cum <- 0
	mov	edx, ecx
	and	edx, -4
.Ltmp2020:
	.p2align	4
.LBB5_15:                               #   Parent Loop BB5_12 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:u <- [DW_OP_plus_uconst 712, DW_OP_deref] $rbp
	#DEBUG_VALUE: cum <- 0
	#DEBUG_VALUE: dec_block16:j <- undef
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 1, DW_OP_stack_value] $rsi
	.cv_loc	65 2 112 0                      # ./fd4_tpl.bak:112:0
	movzx	r8d, byte ptr [rdi + rsi]
.Ltmp2021:
	#DEBUG_VALUE: dec_block16:s <- undef
	movzx	r9d, word ptr [rdi + rsi + 1]
	mov	word ptr [rbp + 2*r8 - 96], r9w
.Ltmp2022:
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 4, DW_OP_stack_value] $rsi
	movzx	r8d, byte ptr [rdi + rsi + 3]
	movzx	r9d, word ptr [rdi + rsi + 4]
	mov	word ptr [rbp + 2*r8 - 96], r9w
.Ltmp2023:
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 7, DW_OP_stack_value] $rsi
	movzx	r8d, byte ptr [rdi + rsi + 6]
	movzx	r9d, word ptr [rdi + rsi + 7]
	mov	word ptr [rbp + 2*r8 - 96], r9w
.Ltmp2024:
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 10, DW_OP_stack_value] $rsi
	movzx	r8d, byte ptr [rdi + rsi + 9]
	movzx	r9d, word ptr [rdi + rsi + 10]
	mov	word ptr [rbp + 2*r8 - 96], r9w
.Ltmp2025:
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 12, DW_OP_stack_value] $rsi
	add	rsi, 12
.Ltmp2026:
	#DEBUG_VALUE: dec_block16:o <- $rsi
	.cv_loc	65 2 112 0                      # ./fd4_tpl.bak:112:0
	add	edx, -4
	jne	.LBB5_15
.Ltmp2027:
.LBB5_16:                               #   in Loop: Header=BB5_12 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:u <- [DW_OP_plus_uconst 712, DW_OP_deref] $rbp
	#DEBUG_VALUE: cum <- 0
	and	ecx, 3
	je	.LBB5_18
.Ltmp2028:
	.p2align	4
.LBB5_17:                               #   Parent Loop BB5_12 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:u <- [DW_OP_plus_uconst 712, DW_OP_deref] $rbp
	#DEBUG_VALUE: cum <- 0
	#DEBUG_VALUE: dec_block16:j <- undef
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 1, DW_OP_stack_value] $rsi
	.cv_loc	65 2 112 0                      # ./fd4_tpl.bak:112:0
	movzx	edx, byte ptr [rdi + rsi]
.Ltmp2029:
	#DEBUG_VALUE: dec_block16:s <- undef
	movzx	r8d, word ptr [rdi + rsi + 1]
	mov	word ptr [rbp + 2*rdx - 96], r8w
.Ltmp2030:
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 3, DW_OP_stack_value] $rsi
	add	rsi, 3
.Ltmp2031:
	#DEBUG_VALUE: dec_block16:o <- $rsi
	.cv_loc	65 2 112 0                      # ./fd4_tpl.bak:112:0
	dec	ecx
	jne	.LBB5_17
.Ltmp2032:
.LBB5_18:                               #   in Loop: Header=BB5_12 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:u <- [DW_OP_plus_uconst 712, DW_OP_deref] $rbp
	#DEBUG_VALUE: cum <- 0
	#DEBUG_VALUE: dec_block16:s <- 0
	#DEBUG_VALUE: cum <- 0
	.cv_loc	65 2 113 0                      # ./fd4_tpl.bak:113:0
	shl	eax, 10
	lea	r14, [rax + 2*rax]
	mov	rax, qword ptr [rbp + 672]      # 8-byte Reload
	lea	rbx, [rax + r14]
	add	r14, qword ptr [rbp + 680]      # 8-byte Folded Reload
	xor	r15d, r15d
	xor	r13d, r13d
	jmp	.LBB5_19
.Ltmp2033:
	.p2align	4
.LBB5_23:                               #   in Loop: Header=BB5_19 Depth=2
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:u <- [DW_OP_plus_uconst 712, DW_OP_deref] $rbp
	#DEBUG_VALUE: cum <- $r13d
	#DEBUG_VALUE: dec_block16:s <- [DW_OP_constu 1, DW_OP_or, DW_OP_stack_value] $r15
	.cv_loc	65 2 113 0                      # ./fd4_tpl.bak:113:0
	add	r13d, r12d
.Ltmp2034:
	#DEBUG_VALUE: cum <- $r13d
	.cv_loc	65 2 113 0                      # ./fd4_tpl.bak:113:0
	add	r15, 2
.Ltmp2035:
	#DEBUG_VALUE: dec_block16:s <- $r15
	.cv_loc	65 2 113 0                      # ./fd4_tpl.bak:113:0
	cmp	r15, 256
	je	.LBB5_24
.Ltmp2036:
.LBB5_19:                               #   Parent Loop BB5_12 Depth=1
                                        # =>  This Inner Loop Header: Depth=2
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:u <- [DW_OP_plus_uconst 712, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:s <- $r15
	#DEBUG_VALUE: cum <- $r13d
	.cv_loc	65 2 113 0                      # ./fd4_tpl.bak:113:0
	movzx	r12d, word ptr [rbp + 2*r15 - 96]
	mov	eax, r13d
	shl	eax, 16
	or	eax, r12d
	mov	dword ptr [r14 + 4*r15 - 4], eax
.Ltmp2037:
	#DEBUG_VALUE: q <- 0
	test	r12d, r12d
.Ltmp2038:
	.cv_loc	65 2 113 0                      # ./fd4_tpl.bak:113:0
	je	.LBB5_21
.Ltmp2039:
# %bb.20:                               #   in Loop: Header=BB5_19 Depth=2
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:u <- [DW_OP_plus_uconst 712, DW_OP_deref] $rbp
	#DEBUG_VALUE: cum <- $r13d
	#DEBUG_VALUE: dec_block16:s <- $r15
	#DEBUG_VALUE: q <- 0
	mov	ecx, r13d
	add	rcx, rbx
	mov	r8d, r12d
.Ltmp2040:
	.cv_loc	65 2 113 0                      # ./fd4_tpl.bak:113:0
	mov	edx, r15d
	vzeroupper
	call	memset
.Ltmp2041:
	#DEBUG_VALUE: q <- undef
.LBB5_21:                               #   in Loop: Header=BB5_19 Depth=2
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:u <- [DW_OP_plus_uconst 712, DW_OP_deref] $rbp
	#DEBUG_VALUE: cum <- $r13d
	#DEBUG_VALUE: dec_block16:s <- $r15
	.cv_loc	65 2 113 0                      # ./fd4_tpl.bak:113:0
	add	r13d, r12d
.Ltmp2042:
	#DEBUG_VALUE: cum <- $r13d
	#DEBUG_VALUE: dec_block16:s <- [DW_OP_constu 1, DW_OP_or, DW_OP_stack_value] $r15
	movzx	r12d, word ptr [rbp + 2*r15 - 94]
	mov	eax, r13d
	shl	eax, 16
	or	eax, r12d
	mov	dword ptr [r14 + 4*r15], eax
.Ltmp2043:
	#DEBUG_VALUE: q <- 0
	test	r12d, r12d
.Ltmp2044:
	.cv_loc	65 2 113 0                      # ./fd4_tpl.bak:113:0
	je	.LBB5_23
.Ltmp2045:
# %bb.22:                               #   in Loop: Header=BB5_19 Depth=2
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_plus_uconst 696] [$rbp+0]
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:u <- [DW_OP_plus_uconst 712, DW_OP_deref] $rbp
	#DEBUG_VALUE: cum <- $r13d
	#DEBUG_VALUE: dec_block16:s <- [DW_OP_constu 1, DW_OP_or, DW_OP_stack_value] $r15
	#DEBUG_VALUE: q <- 0
	mov	ecx, r13d
	add	rcx, rbx
	mov	r8d, r12d
	lea	edx, [r15 + 1]
	.cv_loc	65 2 113 0                      # ./fd4_tpl.bak:113:0
                                        # kill: def $dl killed $dl killed $edx
.Ltmp2046:
	vzeroupper
	call	memset
.Ltmp2047:
	#DEBUG_VALUE: q <- undef
	jmp	.LBB5_23
.Ltmp2048:
.LBB5_25:
	#DEBUG_VALUE: dec_block16:S <- $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	.cv_loc	65 2 115 0                      # ./fd4_tpl.bak:115:0
	add	rcx, 1581056
.Ltmp2049:
	#DEBUG_VALUE: dec_block16:dt <- $rcx
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	vmovdqu	xmm0, xmmword ptr [rdi + rsi]
	vmovdqa	xmmword ptr [rbp - 96], xmm0
.Ltmp2050:
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 16, DW_OP_stack_value] $rsi
	mov	eax, dword ptr [rdi + rsi + 16]
.Ltmp2051:
	#DEBUG_VALUE: dec_block16:len <- undef
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	lea	r10, [rdi + rsi]
	add	r10, 20
.Ltmp2052:
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- undef
	.cv_loc	65 2 116 0                      # ./fd4_tpl.bak:116:0
	mov	r15d, dword ptr [rbp - 96]
.Ltmp2053:
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	mov	r11d, dword ptr [rbp - 92]
.Ltmp2054:
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	mov	r9d, dword ptr [rbp - 88]
.Ltmp2055:
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	mov	r13d, dword ptr [rbp - 84]
.Ltmp2056:
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- 0
	.cv_loc	65 2 118 0                      # ./fd4_tpl.bak:118:0
	cmp	qword ptr [rbp + 952], 4
	mov	qword ptr [rbp + 680], rax      # 8-byte Spill
	jae	.LBB5_27
.Ltmp2057:
# %bb.26:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- $rcx
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- 0
	xor	ebx, ebx
.Ltmp2058:
.LBB5_49:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- $rcx
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	.cv_loc	65 2 122 0                      # ./fd4_tpl.bak:122:0
	lea	rax, [rdi + rsi]
	mov	qword ptr [rbp + 712], rax      # 8-byte Spill
	mov	dword ptr [rbp - 96], r15d
	mov	dword ptr [rbp - 92], r11d
	mov	dword ptr [rbp - 88], r9d
	mov	dword ptr [rbp - 84], r13d
	#DEBUG_VALUE: dec_block16:p <- $r10
.Ltmp2059:
	#DEBUG_VALUE: dec_block16:i <- $rbx
	mov	r13, qword ptr [rbp + 952]
.Ltmp2060:
	.cv_loc	65 2 123 0                      # ./fd4_tpl.bak:123:0
	cmp	rbx, r13
	mov	r14, qword ptr [rbp + 704]      # 8-byte Reload
	jae	.LBB5_57
.Ltmp2061:
# %bb.50:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- $rcx
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:i <- $rbx
	mov	rdx, r12
	xor	eax, eax
	jmp	.LBB5_51
.Ltmp2062:
	.p2align	4
.LBB5_55:                               #   in Loop: Header=BB5_51 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- $rcx
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:i <- $rbx
	#DEBUG_VALUE: rd16:p <- [DW_OP_plus_uconst 720, DW_OP_deref] $rbp
	#DEBUG_VALUE: rd16:i <- $rbx
	.cv_inline_site_id 66 within 65 inlined_at 2 123 0
	.cv_loc	66 2 24 0                       # ./fd4_tpl.bak:24:0
	mov	r9, qword ptr [rbp + 720]       # 8-byte Reload
.Ltmp2063:
	movzx	r9d, word ptr [r9 + 2*rbx]
.Ltmp2064:
	#DEBUG_VALUE: rd16:v <- undef
	.cv_loc	65 2 123 0                      # ./fd4_tpl.bak:123:0
	shr	r9d, 7
	movzx	r9d, r9b
.Ltmp2065:
.LBB5_56:                               #   in Loop: Header=BB5_51 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- $rcx
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:i <- $rbx
	movzx	r9d, byte ptr [rbp + r9 + 416]
	lea	r14, [r9 + 2*r9]
	shl	r14d, 10
	add	r14, rcx
.Ltmp2066:
	#DEBUG_VALUE: get16:t <- $r14
	#DEBUG_VALUE: get16:sym <- [DW_OP_LLVM_arg 0, DW_OP_plus_uconst 704, DW_OP_deref, DW_OP_LLVM_arg 1, DW_OP_plus, DW_OP_stack_value] $rbp, $rbx
	#DEBUG_VALUE: get16:p <- undef
	.cv_inline_site_id 67 within 65 inlined_at 2 123 0
	.cv_loc	67 1 79 0                       # fd4clean.c:79:0
	mov	r9d, r8d
	and	r9d, 2047
.Ltmp2067:
	#DEBUG_VALUE: get16:m <- $r9d
	movzx	r11d, byte ptr [r9 + r14 + 1024]
.Ltmp2068:
	#DEBUG_VALUE: get16:s <- undef
	mov	r14d, dword ptr [r14 + 4*r11]
.Ltmp2069:
	#DEBUG_VALUE: get16:fc <- $r14d
	.cv_loc	67 1 80 0                       # fd4clean.c:80:0
	movzx	r15d, r14w
	shr	r8d, 11
	imul	r8d, r15d
	shr	r14d, 16
.Ltmp2070:
	sub	r9d, r14d
.Ltmp2071:
	add	r9d, r8d
.Ltmp2072:
	#DEBUG_VALUE: get16:v <- $r9d
	#DEBUG_VALUE: get16:v <- undef
	.cv_loc	67 1 81 0                       # fd4clean.c:81:0
	movzx	r8d, word ptr [r10]
.Ltmp2073:
	#DEBUG_VALUE: get16:w <- undef
	xor	r14d, r14d
	cmp	r9d, 32768
	setb	r14b
.Ltmp2074:
	#DEBUG_VALUE: get16:lt <- [DW_OP_LLVM_convert 1 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $r14b
	cmovae	r8d, eax
	#DEBUG_VALUE: get16:v <- undef
	lea	r10, [r10 + 2*r14]
.Ltmp2075:
	#DEBUG_VALUE: dec_block16:p <- $r10
                                        # kill: def $r14b killed $r14b killed $r14 def $r14d
	shl	r14b, 4
.Ltmp2076:
	shlx	r9d, r9d, r14d
	or	r9d, r8d
.Ltmp2077:
	#DEBUG_VALUE: get16:v <- $r9d
	mov	r14, qword ptr [rbp + 704]      # 8-byte Reload
	mov	byte ptr [r14 + rbx], r11b
.Ltmp2078:
	.cv_loc	65 2 123 0                      # ./fd4_tpl.bak:123:0
	mov	dword ptr [rbp + 4*r12 - 96], r9d
	inc	rbx
.Ltmp2079:
	#DEBUG_VALUE: dec_block16:i <- $rbx
	.cv_loc	65 2 123 0                      # ./fd4_tpl.bak:123:0
	cmp	r13, rbx
	je	.LBB5_57
.Ltmp2080:
.LBB5_51:                               # =>This Inner Loop Header: Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- $rcx
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:i <- $rbx
	#DEBUG_VALUE: dec_block16:i <- $rbx
	#DEBUG_VALUE: dec_block16:p <- $r10
	.cv_loc	65 2 123 0                      # ./fd4_tpl.bak:123:0
	mov	r12d, ebx
	and	r12d, 3
	mov	r8d, r12d
	mov	r8d, dword ptr [rbp + 4*r8 - 96]
.Ltmp2081:
	.cv_loc	65 2 107 0                      # ./fd4_tpl.bak:107:0
	cmp	byte ptr [rbp + 735], 0         # 1-byte Folded Reload
.Ltmp2082:
	.cv_loc	65 2 123 0                      # ./fd4_tpl.bak:123:0
	je	.LBB5_55
.Ltmp2083:
# %bb.52:                               #   in Loop: Header=BB5_51 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- $rcx
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:i <- $rbx
	test	rdx, rdx
	je	.LBB5_53
.Ltmp2084:
# %bb.54:                               #   in Loop: Header=BB5_51 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- $rcx
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:i <- $rbx
	movzx	r9d, byte ptr [rdx + rbx]
	jmp	.LBB5_56
.Ltmp2085:
	.p2align	4
.LBB5_53:                               #   in Loop: Header=BB5_51 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- $rcx
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:i <- $rbx
	xor	r9d, r9d
	jmp	.LBB5_56
.Ltmp2086:
.LBB5_57:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- $rcx
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:i <- $rbx
	.cv_loc	65 2 107 0                      # ./fd4_tpl.bak:107:0
	mov	rcx, qword ptr [rbp + 944]
.Ltmp2087:
	mov	rax, qword ptr [rbp + 680]      # 8-byte Reload
	mov	rdx, qword ptr [rbp + 712]      # 8-byte Reload
	add	rdx, rax
	add	rdx, 20
.Ltmp2088:
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	cmp	byte ptr [rbp + 735], 0         # 1-byte Folded Reload
.Ltmp2089:
	#DEBUG_VALUE: dec_block16:i <- 0
	.cv_loc	65 2 125 0                      # ./fd4_tpl.bak:125:0
	je	.LBB5_71
.Ltmp2090:
# %bb.58:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- 0
	.cv_loc	65 2 136 0                      # ./fd4_tpl.bak:136:0
	test	r13, r13
.Ltmp2091:
	je	.LBB5_78
.Ltmp2092:
# %bb.59:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- 0
	cmp	r13, 7
	ja	.LBB5_61
.Ltmp2093:
# %bb.60:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- 0
	xor	r8d, r8d
	jmp	.LBB5_70
.Ltmp2094:
.LBB5_27:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- $rcx
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- 0
	xor	r8d, r8d
	mov	qword ptr [rbp + 696], rcx      # 8-byte Spill
.Ltmp2095:
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	jmp	.LBB5_28
.Ltmp2096:
	.p2align	4
.LBB5_47:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	#DEBUG_VALUE: rd16:p <- [DW_OP_plus_uconst 720, DW_OP_deref] $rbp
	#DEBUG_VALUE: rd16:i <- [DW_OP_constu 3, DW_OP_or, DW_OP_stack_value] $r8
	.cv_inline_site_id 68 within 65 inlined_at 2 120 0
	.cv_loc	68 2 24 0                       # ./fd4_tpl.bak:24:0
	mov	rdx, qword ptr [rbp + 720]      # 8-byte Reload
.Ltmp2097:
	movzx	edx, word ptr [rdx + 2*r8 + 6]
.Ltmp2098:
	#DEBUG_VALUE: rd16:v <- undef
	.cv_loc	65 2 120 0                      # ./fd4_tpl.bak:120:0
	shr	edx, 7
	movzx	edx, dl
.Ltmp2099:
.LBB5_48:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	mov	r15d, dword ptr [rbp + 712]     # 4-byte Reload
	shl	r15b, 4
	shlx	r15d, ebx, r15d
	or	r15d, dword ptr [rbp + 728]     # 4-byte Folded Reload
.Ltmp2100:
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	shl	r11b, 4
	shlx	r11d, r10d, r11d
	or	r11d, eax
.Ltmp2101:
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	mov	cl, r9b
	shl	r9b, 4
	shlx	r9d, r14d, r9d
	or	r9d, r12d
.Ltmp2102:
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	mov	rax, qword ptr [rbp + 672]      # 8-byte Reload
	lea	rax, [rax + 2*rcx]
.Ltmp2103:
	#DEBUG_VALUE: dec_block16:p <- $rax
	movzx	edx, byte ptr [rbp + rdx + 416]
	lea	r10, [rdx + 2*rdx]
	shl	r10d, 10
	mov	rcx, qword ptr [rbp + 696]      # 8-byte Reload
	add	r10, rcx
.Ltmp2104:
	#DEBUG_VALUE: get16:t <- $r10
	#DEBUG_VALUE: get16:v <- $r13d
	#DEBUG_VALUE: get16:p <- undef
	#DEBUG_VALUE: get16:sym <- [DW_OP_LLVM_arg 0, DW_OP_consts 4, DW_OP_div, DW_OP_consts 4, DW_OP_mul, DW_OP_consts 3, DW_OP_LLVM_arg 1, DW_OP_plus_uconst 704, DW_OP_deref, DW_OP_plus, DW_OP_plus, DW_OP_stack_value] $r8, $rbp
	.cv_inline_site_id 69 within 65 inlined_at 2 120 0
	.cv_loc	69 1 79 0                       # fd4clean.c:79:0
	mov	edx, r13d
	and	edx, 2047
.Ltmp2105:
	#DEBUG_VALUE: get16:m <- $edx
	movzx	ebx, byte ptr [rdx + r10 + 1024]
.Ltmp2106:
	#DEBUG_VALUE: get16:s <- undef
	mov	r10d, dword ptr [r10 + 4*rbx]
.Ltmp2107:
	#DEBUG_VALUE: get16:fc <- $r10d
	.cv_loc	69 1 80 0                       # fd4clean.c:80:0
	movzx	r14d, r10w
	shr	r13d, 11
.Ltmp2108:
	imul	r13d, r14d
	shr	r10d, 16
.Ltmp2109:
	sub	edx, r10d
.Ltmp2110:
	add	edx, r13d
.Ltmp2111:
	#DEBUG_VALUE: get16:v <- $edx
	.cv_loc	69 1 81 0                       # fd4clean.c:81:0
	movzx	r14d, word ptr [rax]
.Ltmp2112:
	#DEBUG_VALUE: get16:w <- undef
	xor	r12d, r12d
	cmp	edx, 32768
	setb	r12b
.Ltmp2113:
	#DEBUG_VALUE: get16:lt <- [DW_OP_LLVM_convert 1 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $r12b
	mov	r10d, 0
	cmovae	r14d, r10d
.Ltmp2114:
	#DEBUG_VALUE: get16:v <- undef
	lea	r10, [rax + 2*r12]
.Ltmp2115:
	#DEBUG_VALUE: dec_block16:p <- $r10
	mov	eax, r12d
	shl	al, 4
	shlx	r13d, edx, eax
	or	r13d, r14d
.Ltmp2116:
	#DEBUG_VALUE: get16:v <- $r13d
	mov	rax, qword ptr [rbp + 704]      # 8-byte Reload
	mov	byte ptr [rax + r8 + 3], bl
.Ltmp2117:
	#DEBUG_VALUE: dec_block16:i <- [DW_OP_plus_uconst 4, DW_OP_stack_value] $r8
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	.cv_loc	65 2 118 0                      # ./fd4_tpl.bak:118:0
	lea	rbx, [r8 + 4]
	add	r8, 8
.Ltmp2118:
	cmp	r8, qword ptr [rbp + 952]
	mov	r8, rbx
	mov	r12, qword ptr [rbp + 688]      # 8-byte Reload
.Ltmp2119:
	ja	.LBB5_49
.Ltmp2120:
.LBB5_28:                               # =>This Inner Loop Header: Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	.cv_loc	65 2 107 0                      # ./fd4_tpl.bak:107:0
	cmp	byte ptr [rbp + 735], 0         # 1-byte Folded Reload
.Ltmp2121:
	#DEBUG_VALUE: dec_block16:i <- $r8
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:p <- $r10
	.cv_loc	65 2 119 0                      # ./fd4_tpl.bak:119:0
	je	.LBB5_32
.Ltmp2122:
# %bb.29:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	test	r12, r12
	je	.LBB5_30
.Ltmp2123:
# %bb.31:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	movzx	eax, byte ptr [r12 + r8]
	jmp	.LBB5_33
.Ltmp2124:
	.p2align	4
.LBB5_32:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	#DEBUG_VALUE: rd16:p <- [DW_OP_plus_uconst 720, DW_OP_deref] $rbp
	#DEBUG_VALUE: rd16:i <- $r8
	.cv_inline_site_id 70 within 65 inlined_at 2 119 0
	.cv_loc	70 2 24 0                       # ./fd4_tpl.bak:24:0
	mov	rax, qword ptr [rbp + 720]      # 8-byte Reload
.Ltmp2125:
	movzx	eax, word ptr [rax + 2*r8]
.Ltmp2126:
	#DEBUG_VALUE: rd16:v <- undef
	.cv_loc	65 2 119 0                      # ./fd4_tpl.bak:119:0
	shr	eax, 7
	movzx	eax, al
	jmp	.LBB5_33
.Ltmp2127:
	.p2align	4
.LBB5_30:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	xor	eax, eax
.Ltmp2128:
.LBB5_33:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:x0 <- $r15d
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	movzx	eax, byte ptr [rbp + rax + 416]
	lea	rax, [rax + 2*rax]
	shl	eax, 10
	add	rax, rcx
.Ltmp2129:
	#DEBUG_VALUE: get16:t <- $rax
	#DEBUG_VALUE: get16:v <- $r15d
	#DEBUG_VALUE: get16:p <- undef
	#DEBUG_VALUE: get16:sym <- [DW_OP_LLVM_arg 0, DW_OP_consts 4, DW_OP_div, DW_OP_consts 4, DW_OP_mul, DW_OP_LLVM_arg 1, DW_OP_plus_uconst 704, DW_OP_deref, DW_OP_plus, DW_OP_stack_value] $r8, $rbp
	.cv_inline_site_id 71 within 65 inlined_at 2 119 0
	.cv_loc	71 1 79 0                       # fd4clean.c:79:0
	mov	ebx, r15d
	and	ebx, 2047
.Ltmp2130:
	#DEBUG_VALUE: get16:m <- $ebx
	movzx	edx, byte ptr [rbx + rax + 1024]
.Ltmp2131:
	#DEBUG_VALUE: get16:s <- undef
	mov	eax, dword ptr [rax + 4*rdx]
.Ltmp2132:
	#DEBUG_VALUE: get16:fc <- $eax
	.cv_loc	71 1 80 0                       # fd4clean.c:80:0
	movzx	r14d, ax
	shr	r15d, 11
.Ltmp2133:
	imul	r15d, r14d
	shr	eax, 16
.Ltmp2134:
	sub	ebx, eax
.Ltmp2135:
	add	ebx, r15d
.Ltmp2136:
	#DEBUG_VALUE: get16:v <- $ebx
	.cv_loc	71 1 81 0                       # fd4clean.c:81:0
	movzx	r15d, word ptr [r10]
.Ltmp2137:
	#DEBUG_VALUE: get16:w <- undef
	xor	eax, eax
	cmp	ebx, 32768
	setb	r14b
.Ltmp2138:
	#DEBUG_VALUE: get16:lt <- [DW_OP_LLVM_convert 1 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $r14b
	mov	dword ptr [rbp + 712], r14d     # 4-byte Spill
.Ltmp2139:
	#DEBUG_VALUE: get16:lt <- [DW_OP_plus_uconst 712, DW_OP_deref_size 1, DW_OP_LLVM_convert 1 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	mov	r14d, 0
	cmovae	r15d, r14d
.Ltmp2140:
	#DEBUG_VALUE: get16:v <- undef
	#DEBUG_VALUE: dec_block16:p <- undef
	mov	dword ptr [rbp + 728], r15d     # 4-byte Spill
	mov	r15, qword ptr [rbp + 704]      # 8-byte Reload
	mov	byte ptr [r15 + r8], dl
.Ltmp2141:
	#DEBUG_VALUE: dec_block16:x0 <- undef
	.cv_loc	65 2 107 0                      # ./fd4_tpl.bak:107:0
	cmp	byte ptr [rbp + 735], 0         # 1-byte Folded Reload
.Ltmp2142:
	.cv_loc	65 2 119 0                      # ./fd4_tpl.bak:119:0
	je	.LBB5_37
.Ltmp2143:
# %bb.34:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	test	r12, r12
	je	.LBB5_35
.Ltmp2144:
# %bb.36:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	movzx	r14d, byte ptr [r12 + r8 + 1]
	jmp	.LBB5_38
.Ltmp2145:
	.p2align	4
.LBB5_37:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	#DEBUG_VALUE: rd16:p <- [DW_OP_plus_uconst 720, DW_OP_deref] $rbp
	#DEBUG_VALUE: rd16:i <- [DW_OP_constu 1, DW_OP_or, DW_OP_stack_value] $r8
	.cv_inline_site_id 72 within 65 inlined_at 2 119 0
	.cv_loc	72 2 24 0                       # ./fd4_tpl.bak:24:0
	mov	rdx, qword ptr [rbp + 720]      # 8-byte Reload
.Ltmp2146:
	movzx	edx, word ptr [rdx + 2*r8 + 2]
.Ltmp2147:
	#DEBUG_VALUE: rd16:v <- undef
	.cv_loc	65 2 119 0                      # ./fd4_tpl.bak:119:0
	shr	edx, 7
	movzx	r14d, dl
	jmp	.LBB5_38
.Ltmp2148:
	.p2align	4
.LBB5_35:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	xor	r14d, r14d
.Ltmp2149:
.LBB5_38:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x1 <- $r11d
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	mov	edx, dword ptr [rbp + 712]      # 4-byte Reload
	mov	al, dl
	lea	rdx, [r10 + 2*rax]
.Ltmp2150:
	#DEBUG_VALUE: dec_block16:p <- $rdx
	movzx	eax, byte ptr [rbp + r14 + 416]
	lea	rax, [rax + 2*rax]
	shl	eax, 10
	add	rax, rcx
.Ltmp2151:
	#DEBUG_VALUE: get16:t <- $rax
	#DEBUG_VALUE: get16:v <- $r11d
	#DEBUG_VALUE: get16:p <- undef
	#DEBUG_VALUE: get16:sym <- [DW_OP_LLVM_arg 0, DW_OP_consts 4, DW_OP_div, DW_OP_consts 4, DW_OP_mul, DW_OP_consts 1, DW_OP_LLVM_arg 1, DW_OP_plus_uconst 704, DW_OP_deref, DW_OP_plus, DW_OP_plus, DW_OP_stack_value] $r8, $rbp
	.cv_inline_site_id 73 within 65 inlined_at 2 119 0
	.cv_loc	73 1 79 0                       # fd4clean.c:79:0
	mov	r10d, r11d
	and	r10d, 2047
.Ltmp2152:
	#DEBUG_VALUE: get16:m <- $r10d
	movzx	r12d, byte ptr [r10 + rax + 1024]
.Ltmp2153:
	#DEBUG_VALUE: get16:s <- undef
	mov	eax, dword ptr [rax + 4*r12]
.Ltmp2154:
	#DEBUG_VALUE: get16:fc <- $eax
	.cv_loc	73 1 80 0                       # fd4clean.c:80:0
	movzx	r14d, ax
	shr	r11d, 11
.Ltmp2155:
	imul	r11d, r14d
	shr	eax, 16
.Ltmp2156:
	sub	r10d, eax
.Ltmp2157:
	add	r10d, r11d
.Ltmp2158:
	#DEBUG_VALUE: get16:v <- $r10d
	.cv_loc	73 1 81 0                       # fd4clean.c:81:0
	movzx	eax, word ptr [rdx]
.Ltmp2159:
	#DEBUG_VALUE: get16:w <- undef
	xor	r14d, r14d
	cmp	r10d, 32768
	setb	r11b
.Ltmp2160:
	#DEBUG_VALUE: get16:lt <- [DW_OP_LLVM_convert 1 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $r11b
	mov	ecx, 0
	cmovae	eax, ecx
.Ltmp2161:
	#DEBUG_VALUE: get16:v <- undef
	#DEBUG_VALUE: dec_block16:p <- undef
	mov	byte ptr [r15 + r8 + 1], r12b
.Ltmp2162:
	#DEBUG_VALUE: dec_block16:x1 <- undef
	.cv_loc	65 2 107 0                      # ./fd4_tpl.bak:107:0
	cmp	byte ptr [rbp + 735], 0         # 1-byte Folded Reload
.Ltmp2163:
	.cv_loc	65 2 120 0                      # ./fd4_tpl.bak:120:0
	je	.LBB5_42
.Ltmp2164:
# %bb.39:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	mov	rcx, qword ptr [rbp + 688]      # 8-byte Reload
	test	rcx, rcx
	je	.LBB5_40
.Ltmp2165:
# %bb.41:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	movzx	r12d, byte ptr [rcx + r8 + 2]
	jmp	.LBB5_43
.Ltmp2166:
	.p2align	4
.LBB5_42:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	#DEBUG_VALUE: rd16:p <- [DW_OP_plus_uconst 720, DW_OP_deref] $rbp
	#DEBUG_VALUE: rd16:i <- [DW_OP_constu 2, DW_OP_or, DW_OP_stack_value] $r8
	.cv_inline_site_id 74 within 65 inlined_at 2 120 0
	.cv_loc	74 2 24 0                       # ./fd4_tpl.bak:24:0
	mov	r15, qword ptr [rbp + 720]      # 8-byte Reload
.Ltmp2167:
	movzx	r12d, word ptr [r15 + 2*r8 + 4]
.Ltmp2168:
	#DEBUG_VALUE: rd16:v <- undef
	.cv_loc	65 2 120 0                      # ./fd4_tpl.bak:120:0
	shr	r12d, 7
	movzx	r12d, r12b
	jmp	.LBB5_43
.Ltmp2169:
	.p2align	4
.LBB5_40:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	xor	r12d, r12d
.Ltmp2170:
.LBB5_43:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x2 <- $r9d
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	mov	r14b, r11b
	lea	rcx, [rdx + 2*r14]
.Ltmp2171:
	#DEBUG_VALUE: dec_block16:p <- $rcx
	movzx	edx, byte ptr [rbp + r12 + 416]
	lea	rdx, [rdx + 2*rdx]
	shl	edx, 10
	add	rdx, qword ptr [rbp + 696]      # 8-byte Folded Reload
.Ltmp2172:
	#DEBUG_VALUE: get16:t <- $rdx
	#DEBUG_VALUE: get16:v <- $r9d
	#DEBUG_VALUE: get16:p <- undef
	#DEBUG_VALUE: get16:sym <- [DW_OP_LLVM_arg 0, DW_OP_consts 4, DW_OP_div, DW_OP_consts 4, DW_OP_mul, DW_OP_consts 2, DW_OP_LLVM_arg 1, DW_OP_plus_uconst 704, DW_OP_deref, DW_OP_plus, DW_OP_plus, DW_OP_stack_value] $r8, $rbp
	.cv_inline_site_id 75 within 65 inlined_at 2 120 0
	.cv_loc	75 1 79 0                       # fd4clean.c:79:0
	mov	r14d, r9d
	and	r14d, 2047
.Ltmp2173:
	#DEBUG_VALUE: get16:m <- $r14d
	movzx	r15d, byte ptr [r14 + rdx + 1024]
.Ltmp2174:
	#DEBUG_VALUE: get16:s <- undef
	mov	edx, dword ptr [rdx + 4*r15]
.Ltmp2175:
	#DEBUG_VALUE: get16:fc <- $edx
	.cv_loc	75 1 80 0                       # fd4clean.c:80:0
	movzx	r12d, dx
	shr	r9d, 11
.Ltmp2176:
	imul	r9d, r12d
	shr	edx, 16
.Ltmp2177:
	sub	r14d, edx
.Ltmp2178:
	add	r14d, r9d
.Ltmp2179:
	#DEBUG_VALUE: get16:v <- $r14d
	mov	qword ptr [rbp + 672], rcx      # 8-byte Spill
	.cv_loc	75 1 81 0                       # fd4clean.c:81:0
	movzx	r12d, word ptr [rcx]
.Ltmp2180:
	#DEBUG_VALUE: get16:w <- undef
	xor	ecx, ecx
.Ltmp2181:
	cmp	r14d, 32768
	setb	r9b
.Ltmp2182:
	#DEBUG_VALUE: get16:lt <- [DW_OP_LLVM_convert 1 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $r9b
	mov	edx, 0
	cmovae	r12d, edx
.Ltmp2183:
	#DEBUG_VALUE: get16:v <- undef
	#DEBUG_VALUE: dec_block16:p <- undef
	mov	rdx, qword ptr [rbp + 704]      # 8-byte Reload
	mov	byte ptr [rdx + r8 + 2], r15b
.Ltmp2184:
	#DEBUG_VALUE: dec_block16:x2 <- undef
	.cv_loc	65 2 107 0                      # ./fd4_tpl.bak:107:0
	cmp	byte ptr [rbp + 735], 0         # 1-byte Folded Reload
.Ltmp2185:
	.cv_loc	65 2 120 0                      # ./fd4_tpl.bak:120:0
	je	.LBB5_47
.Ltmp2186:
# %bb.44:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	mov	rdx, qword ptr [rbp + 688]      # 8-byte Reload
	test	rdx, rdx
	je	.LBB5_45
.Ltmp2187:
# %bb.46:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	movzx	edx, byte ptr [rdx + r8 + 3]
	jmp	.LBB5_48
.Ltmp2188:
	.p2align	4
.LBB5_45:                               #   in Loop: Header=BB5_28 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:dt <- [DW_OP_plus_uconst 696, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:x3 <- $r13d
	#DEBUG_VALUE: dec_block16:i <- $r8
	xor	edx, edx
	jmp	.LBB5_48
.Ltmp2189:
.LBB5_71:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- 0
	.cv_loc	65 2 128 0                      # ./fd4_tpl.bak:128:0
	test	r13, r13
.Ltmp2190:
	#DEBUG_VALUE: bp <- 0
	je	.LBB5_78
.Ltmp2191:
# %bb.72:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- 0
	#DEBUG_VALUE: bp <- 0
	xor	eax, eax
	xor	r8d, r8d
	jmp	.LBB5_73
.Ltmp2192:
	.p2align	4
.LBB5_77:                               #   in Loop: Header=BB5_73 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- [DW_OP_LLVM_entry_value 1] $rdx
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- $rax
	.cv_inline_site_id 76 within 65 inlined_at 2 132 0
	.cv_loc	76 2 28 0                       # ./fd4_tpl.bak:28:0
	add	r8, r10
.Ltmp2193:
	#DEBUG_VALUE: bp <- $r8
	xor	r11d, r9d
.Ltmp2194:
	#DEBUG_VALUE: wr16:v <- $r11w
	#DEBUG_VALUE: wr16:p <- $rcx
	#DEBUG_VALUE: wr16:i <- $rax
	#DEBUG_VALUE: wr16:x <- undef
	.cv_inline_site_id 77 within 65 inlined_at 2 132 0
	.cv_loc	77 2 25 0                       # ./fd4_tpl.bak:25:0
	mov	word ptr [rcx + 2*rax], r11w
.Ltmp2195:
	.cv_loc	65 2 128 0                      # ./fd4_tpl.bak:128:0
	inc	rax
.Ltmp2196:
	#DEBUG_VALUE: dec_block16:i <- $rax
	.cv_loc	65 2 128 0                      # ./fd4_tpl.bak:128:0
	cmp	r13, rax
	je	.LBB5_78
.Ltmp2197:
.LBB5_73:                               # =>This Inner Loop Header: Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- [DW_OP_LLVM_entry_value 1] $rdx
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- $rax
	#DEBUG_VALUE: bp <- $r8
	#DEBUG_VALUE: rd16:p <- [DW_OP_plus_uconst 720, DW_OP_deref] $rbp
	#DEBUG_VALUE: rd16:i <- $rax
	.cv_inline_site_id 78 within 65 inlined_at 2 129 0
	.cv_loc	78 2 24 0                       # ./fd4_tpl.bak:24:0
	mov	r9, qword ptr [rbp + 720]       # 8-byte Reload
.Ltmp2198:
	movzx	r9d, word ptr [r9 + 2*rax]
.Ltmp2199:
	#DEBUG_VALUE: rd16:v <- $r9w
	#DEBUG_VALUE: r <- [DW_OP_LLVM_convert 16 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $r9w
	.cv_loc	65 2 129 0                      # ./fd4_tpl.bak:129:0
	movzx	r10d, byte ptr [r14 + rax]
	xor	esi, esi
	test	r10d, r10d
	setne	bl
.Ltmp2200:
	#DEBUG_VALUE: L <- undef
	#DEBUG_VALUE: nz <- [DW_OP_LLVM_convert 1 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $bl
	#DEBUG_VALUE: ln <- undef
	#DEBUG_VALUE: w <- undef
	#DEBUG_VALUE: z <- undef
	#DEBUG_VALUE: bp <- undef
	#DEBUG_VALUE: ordv16:u <- [DW_OP_LLVM_convert 16 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $r9w
	#DEBUG_VALUE: ordv16:s <- [DW_OP_LLVM_convert 16 7, DW_OP_LLVM_convert 32 7, DW_OP_LLVM_convert 32 7, DW_OP_LLVM_convert 16 7, DW_OP_stack_value] $r9w
	#DEBUG_VALUE: d <- undef
	mov	r11d, 32767
.Ltmp2201:
	.cv_inline_site_id 79 within 65 inlined_at 2 132 0
	.cv_loc	79 2 27 0                       # ./fd4_tpl.bak:27:0
	test	r9w, r9w
	js	.LBB5_75
.Ltmp2202:
# %bb.74:                               #   in Loop: Header=BB5_73 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- [DW_OP_LLVM_entry_value 1] $rdx
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- $rax
	#DEBUG_VALUE: rd16:p <- [DW_OP_plus_uconst 720, DW_OP_deref] $rbp
	#DEBUG_VALUE: rd16:i <- $rax
	#DEBUG_VALUE: rd16:v <- $r9w
	#DEBUG_VALUE: r <- [DW_OP_LLVM_convert 16 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $r9w
	#DEBUG_VALUE: nz <- [DW_OP_LLVM_convert 1 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $bl
	#DEBUG_VALUE: ordv16:u <- [DW_OP_LLVM_convert 16 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $r9w
	#DEBUG_VALUE: ordv16:s <- [DW_OP_LLVM_convert 16 7, DW_OP_LLVM_convert 32 7, DW_OP_LLVM_convert 32 7, DW_OP_LLVM_convert 16 7, DW_OP_stack_value] $r9w
	xor	r11d, r11d
.Ltmp2203:
.LBB5_75:                               #   in Loop: Header=BB5_73 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- [DW_OP_LLVM_entry_value 1] $rdx
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- $rax
	#DEBUG_VALUE: r <- [DW_OP_LLVM_convert 16 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $r9w
	#DEBUG_VALUE: nz <- [DW_OP_LLVM_convert 1 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $bl
	#DEBUG_VALUE: ordv16:u <- [DW_OP_LLVM_convert 16 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $r9w
	#DEBUG_VALUE: ordv16:s <- [DW_OP_LLVM_convert 16 7, DW_OP_LLVM_convert 32 7, DW_OP_LLVM_convert 32 7, DW_OP_LLVM_convert 16 7, DW_OP_stack_value] $r9w
	mov	sil, bl
.Ltmp2204:
	#DEBUG_VALUE: nz <- [DW_OP_LLVM_convert 1 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $sil
	sub	r10d, esi
	mov	rdi, r8
	shr	rdi, 3
	mov	ebx, r8d
	and	bl, 7
	shrx	rdi, qword ptr [rdx + rdi], rbx
	shlx	rsi, rsi, r10
.Ltmp2205:
	bzhi	edi, edi, r10d
	or	esi, edi
	mov	edi, esi
	shr	edi
	and	esi, 1
	neg	esi
	xor	esi, edi
.Ltmp2206:
	xor	r9d, r11d
.Ltmp2207:
	.cv_loc	65 2 132 0                      # ./fd4_tpl.bak:132:0
	add	r9d, esi
.Ltmp2208:
	#DEBUG_VALUE: unord16:o <- undef
	#DEBUG_VALUE: unord16:s <- undef
	mov	r11d, 0
.Ltmp2209:
	.cv_loc	76 2 28 0                       # ./fd4_tpl.bak:28:0
	test	r9w, r9w
	jns	.LBB5_77
.Ltmp2210:
# %bb.76:                               #   in Loop: Header=BB5_73 Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- [DW_OP_LLVM_entry_value 1] $rdx
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- $rax
	mov	r11d, 32767
	jmp	.LBB5_77
.Ltmp2211:
.LBB5_61:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- 0
	.cv_loc	65 2 136 0                      # ./fd4_tpl.bak:136:0
	cmp	r13, 64
	jae	.LBB5_63
.Ltmp2212:
# %bb.62:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- 0
	xor	r8d, r8d
	jmp	.LBB5_67
.Ltmp2213:
.LBB5_63:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:o <- [DW_OP_plus_uconst 20, DW_OP_stack_value] $rsi
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- 0
	mov	r8, r13
	and	r8, -64
	add	rsi, rax
.Ltmp2214:
	lea	rax, [rdi + rsi]
	add	rax, 68
	xor	r9d, r9d
.Ltmp2215:
	.p2align	4
.LBB5_64:                               # =>This Inner Loop Header: Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- 0
	.cv_loc	65 2 137 0                      # ./fd4_tpl.bak:137:0
	vpmovzxbw	ymm0, xmmword ptr [r14 + r9] # ymm0 = mem[0],zero,mem[1],zero,mem[2],zero,mem[3],zero,mem[4],zero,mem[5],zero,mem[6],zero,mem[7],zero,mem[8],zero,mem[9],zero,mem[10],zero,mem[11],zero,mem[12],zero,mem[13],zero,mem[14],zero,mem[15],zero
	vpmovzxbw	ymm1, xmmword ptr [r14 + r9 + 16] # ymm1 = mem[0],zero,mem[1],zero,mem[2],zero,mem[3],zero,mem[4],zero,mem[5],zero,mem[6],zero,mem[7],zero,mem[8],zero,mem[9],zero,mem[10],zero,mem[11],zero,mem[12],zero,mem[13],zero,mem[14],zero,mem[15],zero
	vpmovzxbw	ymm2, xmmword ptr [r14 + r9 + 32] # ymm2 = mem[0],zero,mem[1],zero,mem[2],zero,mem[3],zero,mem[4],zero,mem[5],zero,mem[6],zero,mem[7],zero,mem[8],zero,mem[9],zero,mem[10],zero,mem[11],zero,mem[12],zero,mem[13],zero,mem[14],zero,mem[15],zero
	vpmovzxbw	ymm3, xmmword ptr [r14 + r9 + 48] # ymm3 = mem[0],zero,mem[1],zero,mem[2],zero,mem[3],zero,mem[4],zero,mem[5],zero,mem[6],zero,mem[7],zero,mem[8],zero,mem[9],zero,mem[10],zero,mem[11],zero,mem[12],zero,mem[13],zero,mem[14],zero,mem[15],zero
	.cv_loc	65 2 139 0                      # ./fd4_tpl.bak:139:0
	vpmovzxbw	ymm4, xmmword ptr [rax + r9 - 48] # ymm4 = mem[0],zero,mem[1],zero,mem[2],zero,mem[3],zero,mem[4],zero,mem[5],zero,mem[6],zero,mem[7],zero,mem[8],zero,mem[9],zero,mem[10],zero,mem[11],zero,mem[12],zero,mem[13],zero,mem[14],zero,mem[15],zero
	vpmovzxbw	ymm5, xmmword ptr [rax + r9 - 32] # ymm5 = mem[0],zero,mem[1],zero,mem[2],zero,mem[3],zero,mem[4],zero,mem[5],zero,mem[6],zero,mem[7],zero,mem[8],zero,mem[9],zero,mem[10],zero,mem[11],zero,mem[12],zero,mem[13],zero,mem[14],zero,mem[15],zero
	vpmovzxbw	ymm6, xmmword ptr [rax + r9 - 16] # ymm6 = mem[0],zero,mem[1],zero,mem[2],zero,mem[3],zero,mem[4],zero,mem[5],zero,mem[6],zero,mem[7],zero,mem[8],zero,mem[9],zero,mem[10],zero,mem[11],zero,mem[12],zero,mem[13],zero,mem[14],zero,mem[15],zero
	vpmovzxbw	ymm7, xmmword ptr [rax + r9] # ymm7 = mem[0],zero,mem[1],zero,mem[2],zero,mem[3],zero,mem[4],zero,mem[5],zero,mem[6],zero,mem[7],zero,mem[8],zero,mem[9],zero,mem[10],zero,mem[11],zero,mem[12],zero,mem[13],zero,mem[14],zero,mem[15],zero
	.cv_loc	65 2 143 0                      # ./fd4_tpl.bak:143:0
	vpsllw	ymm8, ymm4, 15
	vpsllw	ymm9, ymm5, 15
	vpsllw	ymm10, ymm6, 15
	vpsllw	ymm11, ymm7, 15
	vpsllw	ymm0, ymm0, 7
	vpor	ymm0, ymm8, ymm0
	vpsllw	ymm1, ymm1, 7
	vpor	ymm1, ymm9, ymm1
	vpsllw	ymm2, ymm2, 7
	vpor	ymm2, ymm10, ymm2
	vpsllw	ymm3, ymm3, 7
	vpor	ymm3, ymm11, ymm3
	vpsrlw	ymm4, ymm4, 1
	vpor	ymm0, ymm0, ymm4
	vpsrlw	ymm4, ymm5, 1
	vpor	ymm1, ymm1, ymm4
	vpsrlw	ymm4, ymm6, 1
	vpor	ymm2, ymm2, ymm4
	vpsrlw	ymm4, ymm7, 1
	vpor	ymm3, ymm3, ymm4
.Ltmp2216:
	.cv_inline_site_id 80 within 65 inlined_at 2 143 0
	.cv_loc	80 2 25 0                       # ./fd4_tpl.bak:25:0
	vmovdqu	ymmword ptr [rcx + 2*r9], ymm0
	vmovdqu	ymmword ptr [rcx + 2*r9 + 32], ymm1
	vmovdqu	ymmword ptr [rcx + 2*r9 + 64], ymm2
	vmovdqu	ymmword ptr [rcx + 2*r9 + 96], ymm3
.Ltmp2217:
	.cv_loc	65 2 136 0                      # ./fd4_tpl.bak:136:0
	add	r9, 64
	cmp	r8, r9
	jne	.LBB5_64
.Ltmp2218:
# %bb.65:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- 0
	.cv_loc	65 2 136 0                      # ./fd4_tpl.bak:136:0
	cmp	r13, r8
	je	.LBB5_78
.Ltmp2219:
# %bb.66:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- 0
	test	r13b, 56
	je	.LBB5_70
.Ltmp2220:
.LBB5_67:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- 0
	mov	rax, r8
	mov	r8, r13
	and	r8, -8
.Ltmp2221:
	.p2align	4
.LBB5_68:                               # =>This Inner Loop Header: Depth=1
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:p <- $r10
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- 0
	.cv_loc	65 2 137 0                      # ./fd4_tpl.bak:137:0
	vpmovzxbw	xmm0, qword ptr [r14 + rax] # xmm0 = mem[0],zero,mem[1],zero,mem[2],zero,mem[3],zero,mem[4],zero,mem[5],zero,mem[6],zero,mem[7],zero
	.cv_loc	65 2 139 0                      # ./fd4_tpl.bak:139:0
	vpmovzxbw	xmm1, qword ptr [rdx + rax] # xmm1 = mem[0],zero,mem[1],zero,mem[2],zero,mem[3],zero,mem[4],zero,mem[5],zero,mem[6],zero,mem[7],zero
	.cv_loc	65 2 143 0                      # ./fd4_tpl.bak:143:0
	vpsllw	xmm2, xmm1, 15
	vpsllw	xmm0, xmm0, 7
	vpor	xmm0, xmm2, xmm0
	vpsrlw	xmm1, xmm1, 1
	vpor	xmm0, xmm0, xmm1
.Ltmp2222:
	.cv_loc	80 2 25 0                       # ./fd4_tpl.bak:25:0
	vmovdqu	xmmword ptr [rcx + 2*rax], xmm0
.Ltmp2223:
	.cv_loc	65 2 136 0                      # ./fd4_tpl.bak:136:0
	add	rax, 8
	cmp	r8, rax
	jne	.LBB5_68
.Ltmp2224:
.LBB5_69:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	.cv_loc	65 2 136 0                      # ./fd4_tpl.bak:136:0
	cmp	r13, r8
	je	.LBB5_78
.Ltmp2225:
.LBB5_70:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- $rdi
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	#DEBUG_VALUE: dec_block16:i <- $r8
	.cv_loc	65 2 137 0                      # ./fd4_tpl.bak:137:0
	movzx	eax, byte ptr [r14 + r8]
.Ltmp2226:
	#DEBUG_VALUE: e <- undef
	.cv_loc	65 2 139 0                      # ./fd4_tpl.bak:139:0
	movzx	r9d, byte ptr [rdx + r8]
.Ltmp2227:
	#DEBUG_VALUE: v <- undef
	.cv_loc	65 2 143 0                      # ./fd4_tpl.bak:143:0
	mov	r10d, r9d
	shl	r10d, 15
	shl	eax, 7
	or	eax, r10d
	shr	r9d
	or	r9d, eax
.Ltmp2228:
	#DEBUG_VALUE: wr16:v <- $r9w
	#DEBUG_VALUE: wr16:p <- $rcx
	#DEBUG_VALUE: wr16:i <- $r8
	#DEBUG_VALUE: wr16:x <- undef
	.cv_loc	80 2 25 0                       # ./fd4_tpl.bak:25:0
	mov	word ptr [rcx + 2*r8], r9w
.Ltmp2229:
	.cv_loc	65 2 136 0                      # ./fd4_tpl.bak:136:0
	inc	r8
.Ltmp2230:
	#DEBUG_VALUE: dec_block16:i <- $r8
	.cv_loc	65 2 136 0                      # ./fd4_tpl.bak:136:0
	jmp	.LBB5_69
.Ltmp2231:
.LBB5_78:
	#DEBUG_VALUE: dec_block16:S <- [DW_OP_LLVM_entry_value 1] $rcx
	#DEBUG_VALUE: dec_block16:in <- [DW_OP_LLVM_entry_value 1] $rdx
	#DEBUG_VALUE: dec_block16:R <- [DW_OP_plus_uconst 720] [$rbp+0]
	#DEBUG_VALUE: dec_block16:X <- [DW_OP_plus_uconst 688] [$rbp+0]
	#DEBUG_VALUE: dec_block16:T <- [DW_OP_plus_uconst 944] [$rbp+0]
	#DEBUG_VALUE: dec_block16:n <- [DW_OP_plus_uconst 952] [$rbp+0]
	#DEBUG_VALUE: dec_block16:mode <- [DW_OP_plus_uconst 735, DW_OP_deref_size 1, DW_OP_LLVM_convert 8 7, DW_OP_LLVM_convert 32 7, DW_OP_stack_value] $rbp
	#DEBUG_VALUE: dec_block16:sym <- [DW_OP_plus_uconst 704, DW_OP_deref] $rbp
	#DEBUG_VALUE: dec_block16:raw <- $rdx
	.cv_loc	65 2 146 0                      # ./fd4_tpl.bak:146:0
	vmovaps	xmm6, xmmword ptr [rbp + 736]   # 16-byte Reload
	vmovaps	xmm7, xmmword ptr [rbp + 752]   # 16-byte Reload
	vmovaps	xmm8, xmmword ptr [rbp + 768]   # 16-byte Reload
	vmovaps	xmm9, xmmword ptr [rbp + 784]   # 16-byte Reload
	vmovaps	xmm10, xmmword ptr [rbp + 800]  # 16-byte Reload
	vmovaps	xmm11, xmmword ptr [rbp + 816]  # 16-byte Reload
	.seh_startepilogue
	add	rsp, 968
	pop	rbx
	pop	rdi
	pop	rsi
	pop	r12
	pop	r13
	pop	r14
	pop	r15
	pop	rbp
	.seh_endepilogue
	vzeroupper
	ret
.Ltmp2232:
.Lfunc_end5:
	.seh_endproc
                                        # -- End function
	.section	.rdata,"dr"
.L.str:                                 # @.str
	.asciz	"usage: fastdelta4 W target reference|- side|- out|- [threads] [block] [reps]\n"

	.lcomm	W,4,4                           # @W
	.lcomm	Tg,8,8                          # @Tg
	.lcomm	B,8,8                           # @B
	.lcomm	Rf,8,8                          # @Rf
.L.str.2:                               # @.str.2
	.asciz	"bad reference\n"

.L.str.3:                               # @.str.3
	.asciz	"bad input\n"

	.lcomm	N,8,8                           # @N
	.lcomm	Sd,8,8                          # @Sd
.L.str.4:                               # @.str.4
	.asciz	"bad side context\n"

	.lcomm	nblocks,8,8                     # @nblocks
	.lcomm	blk,8,8                         # @blk
	.lcomm	blen_,8,8                       # @blen_
	.lcomm	boff,8,8                        # @boff
	.lcomm	Back,8,8                        # @Back
	.lcomm	decoding,1,4                    # @decoding
	.lcomm	instream,8,8                    # @instream
.L.str.7:                               # @.str.7
	.asciz	"wb"

.L.str.8:                               # @.str.8
	.asciz	"bytes=%zu pct=%.2f enc_MBps=%.0f dec_MBps=%.0f delta_blocks=%zu/%zu narrowed_to_16bit=%zu threads=%d hash=%016llx BIT-EXACT\n"

.L.str.9:                               # @.str.9
	.asciz	"rb"

	.lcomm	nextjob,4,4                     # @nextjob
.Lstr:                                  # @str
	.asciz	"MISMATCH"

	.section	.debug$S,"dr"
	.p2align	2, 0x0
	.long	4                               # Debug section magic
	.long	241
	.long	.Ltmp2234-.Ltmp2233             # Subsection size
.Ltmp2233:
	.short	.Ltmp2236-.Ltmp2235             # Record length
.Ltmp2235:
	.short	4353                            # Record kind: S_OBJNAME
	.long	0                               # Signature
	.asciz	"C:/Users/Sofi Budman/AppData/Local/zig/tmp/5e9618cf4bf4450f-fd4clean.s" # Object name
	.p2align	2, 0x0
.Ltmp2236:
	.short	.Ltmp2238-.Ltmp2237             # Record length
.Ltmp2237:
	.short	4412                            # Record kind: S_COMPILE3
	.long	0                               # Flags and language
	.short	208                             # CPUType
	.short	21                              # Frontend version
	.short	1
	.short	0
	.short	0
	.short	21010                           # Backend version
	.short	0
	.short	0
	.short	0
	.asciz	"clang version 21.1.0"          # Null-terminated compiler version string
	.p2align	2, 0x0
.Ltmp2238:
.Ltmp2234:
	.p2align	2, 0x0
	.long	246                             # Inlinee lines subsection
	.long	.Ltmp2240-.Ltmp2239             # Subsection size
.Ltmp2239:
	.long	0                               # Inlinee lines signature

                                        # Inlined function now starts at fd4clean.c:165
	.long	4098                            # Type index of inlined function
	.cv_filechecksumoffset	1               # Offset into filechecksum table
	.long	165                             # Starting line number

                                        # Inlined function run starts at fd4clean.c:164
	.long	4101                            # Type index of inlined function
	.cv_filechecksumoffset	1               # Offset into filechecksum table
	.long	164                             # Starting line number

                                        # Inlined function fnv starts at fd4clean.c:182
	.long	4106                            # Type index of inlined function
	.cv_filechecksumoffset	1               # Offset into filechecksum table
	.long	182                             # Starting line number

                                        # Inlined function work starts at fd4clean.c:148
	.long	4109                            # Type index of inlined function
	.cv_filechecksumoffset	1               # Offset into filechecksum table
	.long	148                             # Starting line number

                                        # Inlined function enc_job starts at fd4clean.c:122
	.long	4137                            # Type index of inlined function
	.cv_filechecksumoffset	1               # Offset into filechecksum table
	.long	122                             # Starting line number

                                        # Inlined function dec_job starts at fd4clean.c:137
	.long	4140                            # Type index of inlined function
	.cv_filechecksumoffset	1               # Offset into filechecksum table
	.long	137                             # Starting line number

                                        # Inlined function dec_block32 starts at ./fd4_tpl.bak:104
	.long	4144                            # Type index of inlined function
	.cv_filechecksumoffset	2               # Offset into filechecksum table
	.long	104                             # Starting line number

                                        # Inlined function f32_to_f16 starts at fd4clean.c:106
	.long	4147                            # Type index of inlined function
	.cv_filechecksumoffset	1               # Offset into filechecksum table
	.long	106                             # Starting line number

                                        # Inlined function f16_to_f32 starts at fd4clean.c:115
	.long	4150                            # Type index of inlined function
	.cv_filechecksumoffset	1               # Offset into filechecksum table
	.long	115                             # Starting line number

                                        # Inlined function enc_block32 starts at ./fd4_tpl.bak:30
	.long	4153                            # Type index of inlined function
	.cv_filechecksumoffset	2               # Offset into filechecksum table
	.long	30                              # Starting line number

                                        # Inlined function rd32 starts at ./fd4_tpl.bak:24
	.long	4155                            # Type index of inlined function
	.cv_filechecksumoffset	2               # Offset into filechecksum table
	.long	24                              # Starting line number

                                        # Inlined function ordv32 starts at ./fd4_tpl.bak:27
	.long	4158                            # Type index of inlined function
	.cv_filechecksumoffset	2               # Offset into filechecksum table
	.long	27                              # Starting line number

                                        # Inlined function cost_row starts at fd4clean.c:90
	.long	4163                            # Type index of inlined function
	.cv_filechecksumoffset	1               # Offset into filechecksum table
	.long	90                              # Starting line number

                                        # Inlined function get16 starts at fd4clean.c:77
	.long	4169                            # Type index of inlined function
	.cv_filechecksumoffset	1               # Offset into filechecksum table
	.long	77                              # Starting line number

                                        # Inlined function unord32 starts at ./fd4_tpl.bak:28
	.long	4172                            # Type index of inlined function
	.cv_filechecksumoffset	2               # Offset into filechecksum table
	.long	28                              # Starting line number

                                        # Inlined function wr32 starts at ./fd4_tpl.bak:25
	.long	4175                            # Type index of inlined function
	.cv_filechecksumoffset	2               # Offset into filechecksum table
	.long	25                              # Starting line number

                                        # Inlined function normalise starts at fd4clean.c:42
	.long	4178                            # Type index of inlined function
	.cv_filechecksumoffset	1               # Offset into filechecksum table
	.long	42                              # Starting line number

                                        # Inlined function build_enc starts at fd4clean.c:56
	.long	4183                            # Type index of inlined function
	.cv_filechecksumoffset	1               # Offset into filechecksum table
	.long	56                              # Starting line number

                                        # Inlined function put16 starts at fd4clean.c:70
	.long	4190                            # Type index of inlined function
	.cv_filechecksumoffset	1               # Offset into filechecksum table
	.long	70                              # Starting line number

                                        # Inlined function rd16 starts at ./fd4_tpl.bak:24
	.long	4191                            # Type index of inlined function
	.cv_filechecksumoffset	2               # Offset into filechecksum table
	.long	24                              # Starting line number

                                        # Inlined function ordv16 starts at ./fd4_tpl.bak:27
	.long	4192                            # Type index of inlined function
	.cv_filechecksumoffset	2               # Offset into filechecksum table
	.long	27                              # Starting line number

                                        # Inlined function unord16 starts at ./fd4_tpl.bak:28
	.long	4193                            # Type index of inlined function
	.cv_filechecksumoffset	2               # Offset into filechecksum table
	.long	28                              # Starting line number

                                        # Inlined function wr16 starts at ./fd4_tpl.bak:25
	.long	4194                            # Type index of inlined function
	.cv_filechecksumoffset	2               # Offset into filechecksum table
	.long	25                              # Starting line number
.Ltmp2240:
	.p2align	2, 0x0
	.long	241                             # Symbol subsection for main
	.long	.Ltmp2242-.Ltmp2241             # Subsection size
.Ltmp2241:
	.short	.Ltmp2244-.Ltmp2243             # Record length
.Ltmp2243:
	.short	4423                            # Record kind: S_GPROC32_ID
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	0                               # PtrNext
	.long	.Lfunc_end0-main                # Code size
	.long	0                               # Offset after prologue
	.long	0                               # Offset before epilogue
	.long	4198                            # Function type index
	.secrel32	main                    # Function section relative address
	.secidx	main                            # Function section index
	.byte	129                             # Flags
	.asciz	"main"                          # Function name
	.p2align	2, 0x0
.Ltmp2244:
	.short	.Ltmp2246-.Ltmp2245             # Record length
.Ltmp2245:
	.short	4114                            # Record kind: S_FRAMEPROC
	.long	2320                            # FrameSize
	.long	0                               # Padding
	.long	0                               # Offset of padding
	.long	56                              # Bytes of callee saved registers
	.long	0                               # Exception handler offset
	.short	0                               # Exception handler section
	.long	1220608                         # Flags (defines frame register)
	.p2align	2, 0x0
.Ltmp2246:
	.short	.Ltmp2248-.Ltmp2247             # Record length
.Ltmp2247:
	.short	4456                            # Record kind: S_INLINEES
	.long	3                               # Count
	.long	4098                            # Inlinee
	.long	4101                            # Inlinee
	.long	4106                            # Inlinee
	.p2align	2, 0x0
.Ltmp2248:
	.short	.Ltmp2250-.Ltmp2249             # Record length
.Ltmp2249:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	1                               # Flags
	.asciz	"argc"
	.p2align	2, 0x0
.Ltmp2250:
	.cv_def_range	 .Lfunc_begin0 .Ltmp0, reg, 18
	.cv_def_range	 .Ltmp0 .Ltmp3 .Ltmp4 .Ltmp19 .Ltmp21 .Ltmp23, reg, 23
	.short	.Ltmp2252-.Ltmp2251             # Record length
.Ltmp2251:
	.short	4414                            # Record kind: S_LOCAL
	.long	4195                            # TypeIndex
	.short	1                               # Flags
	.asciz	"argv"
	.p2align	2, 0x0
.Ltmp2252:
	.cv_def_range	 .Lfunc_begin0 .Ltmp0, reg, 331
	.cv_def_range	 .Ltmp0 .Ltmp33 .Ltmp34 .Ltmp38, reg, 329
	.cv_def_range	 .Ltmp38 .Lfunc_end0, frame_ptr_rel, 2016
	.short	.Ltmp2254-.Ltmp2253             # Record length
.Ltmp2253:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	0                               # Flags
	.asciz	"nb"
	.p2align	2, 0x0
.Ltmp2254:
	.cv_def_range	 .Ltmp0 .Ltmp186, frame_ptr_rel, 2024
	.short	.Ltmp2256-.Ltmp2255             # Record length
.Ltmp2255:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	0                               # Flags
	.asciz	"rn"
	.p2align	2, 0x0
.Ltmp2256:
	.cv_def_range	 .Ltmp0 .Ltmp186, frame_ptr_rel, 2032
	.short	.Ltmp2258-.Ltmp2257             # Record length
.Ltmp2257:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	0                               # Flags
	.asciz	"sn"
	.p2align	2, 0x0
.Ltmp2258:
	.cv_def_range	 .Ltmp0 .Ltmp186, frame_ptr_rel, 2040
	.short	.Ltmp2260-.Ltmp2259             # Record length
.Ltmp2259:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"total"                         # Name
	.p2align	2, 0x0
.Ltmp2260:
	.short	.Ltmp2262-.Ltmp2261             # Record length
.Ltmp2261:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"nd"                            # Name
	.p2align	2, 0x0
.Ltmp2262:
	.short	.Ltmp2264-.Ltmp2263             # Record length
.Ltmp2263:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"nn"                            # Name
	.p2align	2, 0x0
.Ltmp2264:
	.short	.Ltmp2266-.Ltmp2265             # Record length
.Ltmp2265:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x01, 0x00                      # Value
	.asciz	"threads"                       # Name
	.p2align	2, 0x0
.Ltmp2266:
	.short	.Ltmp2268-.Ltmp2267             # Record length
.Ltmp2267:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x03, 0x00                      # Value
	.asciz	"reps"                          # Name
	.p2align	2, 0x0
.Ltmp2268:
	.short	.Ltmp2270-.Ltmp2269             # Record length
.Ltmp2269:
	.short	4414                            # Record kind: S_LOCAL
	.long	65                              # TypeIndex
	.short	0                               # Flags
	.asciz	"te"
	.p2align	2, 0x0
.Ltmp2270:
	.cv_def_range	 .Ltmp43 .Ltmp60, reg, 160
	.short	.Ltmp2272-.Ltmp2271             # Record length
.Ltmp2271:
	.short	4414                            # Record kind: S_LOCAL
	.long	65                              # TypeIndex
	.short	0                               # Flags
	.asciz	"td"
	.p2align	2, 0x0
.Ltmp2272:
	.cv_def_range	 .Ltmp118 .Ltmp138, reg, 161
	.short	.Ltmp2274-.Ltmp2273             # Record length
.Ltmp2273:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"rep"                           # Name
	.p2align	2, 0x0
.Ltmp2274:
	.short	.Ltmp2276-.Ltmp2275             # Record length
.Ltmp2275:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"j"                             # Name
	.p2align	2, 0x0
.Ltmp2276:
	.short	.Ltmp2278-.Ltmp2277             # Record length
.Ltmp2277:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	0                               # Flags
	.asciz	"out"
	.p2align	2, 0x0
.Ltmp2278:
	.cv_def_range	 .Ltmp81 .Ltmp89, reg, 328
	.cv_def_range	 .Ltmp89 .Lfunc_end0, frame_ptr_rel, 2048
	.short	.Ltmp2280-.Ltmp2279             # Record length
.Ltmp2279:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	0                               # Flags
	.asciz	"n64"
	.p2align	2, 0x0
.Ltmp2280:
	.cv_def_range	 .Ltmp82 .Ltmp97 .Ltmp113 .Ltmp114 .Ltmp168 .Ltmp172, reg, 336
	.short	.Ltmp2282-.Ltmp2281             # Record length
.Ltmp2281:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	0                               # Flags
	.asciz	"b64"
	.p2align	2, 0x0
.Ltmp2282:
	.cv_def_range	 .Ltmp83 .Ltmp92 .Ltmp113 .Ltmp114, reg, 330
	.short	.Ltmp2284-.Ltmp2283             # Record length
.Ltmp2283:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"o"                             # Name
	.p2align	2, 0x0
.Ltmp2284:
	.short	.Ltmp2286-.Ltmp2285             # Record length
.Ltmp2285:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"l"
	.p2align	2, 0x0
.Ltmp2286:
	.cv_def_range	 .Ltmp99 .Ltmp102, reg, 361
	.cv_def_range	 .Ltmp104 .Ltmp113, reg, 18
	.short	.Ltmp2288-.Ltmp2287             # Record length
.Ltmp2287:
	.short	4355                            # Record kind: S_BLOCK32
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	.Ltmp61-.Ltmp44                 # Code size
	.secrel32	.Ltmp44                 # Function section relative address
	.secidx	.Lfunc_begin0                   # Function section index
	.byte	0                               # Lexical block name
	.p2align	2, 0x0
.Ltmp2288:
	.short	.Ltmp2290-.Ltmp2289             # Record length
.Ltmp2289:
	.short	4414                            # Record kind: S_LOCAL
	.long	65                              # TypeIndex
	.short	0                               # Flags
	.asciz	"t0"
	.p2align	2, 0x0
.Ltmp2290:
	.cv_def_range	 .Ltmp59 .Ltmp61, reg, 154
	.short	2                               # Record length
	.short	6                               # Record kind: S_END
	.short	.Ltmp2292-.Ltmp2291             # Record length
.Ltmp2291:
	.short	4355                            # Record kind: S_BLOCK32
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	.Ltmp136-.Ltmp119               # Code size
	.secrel32	.Ltmp119                # Function section relative address
	.secidx	.Lfunc_begin0                   # Function section index
	.byte	0                               # Lexical block name
	.p2align	2, 0x0
.Ltmp2292:
	.short	.Ltmp2294-.Ltmp2293             # Record length
.Ltmp2293:
	.short	4414                            # Record kind: S_LOCAL
	.long	65                              # TypeIndex
	.short	0                               # Flags
	.asciz	"t0"
	.p2align	2, 0x0
.Ltmp2294:
	.cv_def_range	 .Ltmp131 .Ltmp134, reg, 252
	.cv_def_range	 .Ltmp134 .Ltmp138, reg, 154
	.short	2                               # Record length
	.short	6                               # Record kind: S_END
	.short	.Ltmp2296-.Ltmp2295             # Record length
.Ltmp2295:
	.short	4355                            # Record kind: S_BLOCK32
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	.Ltmp147-.Ltmp143               # Code size
	.secrel32	.Ltmp143                # Function section relative address
	.secidx	.Lfunc_begin0                   # Function section index
	.byte	0                               # Lexical block name
	.p2align	2, 0x0
.Ltmp2296:
	.short	.Ltmp2298-.Ltmp2297             # Record length
.Ltmp2297:
	.short	4414                            # Record kind: S_LOCAL
	.long	4200                            # TypeIndex
	.short	0                               # Flags
	.asciz	"f"
	.p2align	2, 0x0
.Ltmp2298:
	.cv_def_range	 .Ltmp144 .Ltmp146, reg, 328
	.cv_def_range	 .Ltmp146 .Ltmp147, reg, 332
	.short	2                               # Record length
	.short	6                               # Record kind: S_END
	.short	.Ltmp2300-.Ltmp2299             # Record length
.Ltmp2299:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4098                            # Inlinee type index
	.cv_inline_linetable	1 1 165 .Lfunc_begin0 .Lfunc_end0
	.p2align	2, 0x0
.Ltmp2300:
	.short	.Ltmp2302-.Ltmp2301             # Record length
.Ltmp2301:
	.short	4414                            # Record kind: S_LOCAL
	.long	4211                            # TypeIndex
	.short	0                               # Flags
	.asciz	"f"
	.p2align	2, 0x0
.Ltmp2302:
	.cv_def_range	 .Ltmp45 .Ltmp47, frame_ptr_rel, -48
	.short	.Ltmp2304-.Ltmp2303             # Record length
.Ltmp2303:
	.short	4414                            # Record kind: S_LOCAL
	.long	4211                            # TypeIndex
	.short	0                               # Flags
	.asciz	"c"
	.p2align	2, 0x0
.Ltmp2304:
	.cv_def_range	 .Ltmp45 .Ltmp49, frame_ptr_rel, 2112
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2306-.Ltmp2305             # Record length
.Ltmp2305:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4101                            # Inlinee type index
	.cv_inline_linetable	2 1 164 .Lfunc_begin0 .Lfunc_end0
	.p2align	2, 0x0
.Ltmp2306:
	.short	.Ltmp2308-.Ltmp2307             # Record length
.Ltmp2307:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	1                               # Flags
	.asciz	"threads"
	.p2align	2, 0x0
.Ltmp2308:
	.cv_def_range	 .Ltmp46 .Ltmp55, frame_ptr_rel, 2008
	.short	.Ltmp2310-.Ltmp2309             # Record length
.Ltmp2309:
	.short	4414                            # Record kind: S_LOCAL
	.long	4213                            # TypeIndex
	.short	0                               # Flags
	.asciz	"h"
	.p2align	2, 0x0
.Ltmp2310:
	.cv_def_range	 .Ltmp46 .Ltmp55, frame_ptr_rel, -48
	.short	.Ltmp2312-.Ltmp2311             # Record length
.Ltmp2311:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"i"                             # Name
	.p2align	2, 0x0
.Ltmp2312:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2314-.Ltmp2313             # Record length
.Ltmp2313:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4098                            # Inlinee type index
	.cv_inline_linetable	3 1 165 .Lfunc_begin0 .Lfunc_end0
	.p2align	2, 0x0
.Ltmp2314:
	.short	.Ltmp2316-.Ltmp2315             # Record length
.Ltmp2315:
	.short	4414                            # Record kind: S_LOCAL
	.long	4211                            # TypeIndex
	.short	0                               # Flags
	.asciz	"f"
	.p2align	2, 0x0
.Ltmp2316:
	.cv_def_range	 .Ltmp56 .Ltmp57, frame_ptr_rel, -48
	.short	.Ltmp2318-.Ltmp2317             # Record length
.Ltmp2317:
	.short	4414                            # Record kind: S_LOCAL
	.long	4211                            # TypeIndex
	.short	0                               # Flags
	.asciz	"c"
	.p2align	2, 0x0
.Ltmp2318:
	.cv_def_range	 .Ltmp55 .Ltmp58, frame_ptr_rel, 2112
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2320-.Ltmp2319             # Record length
.Ltmp2319:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4098                            # Inlinee type index
	.cv_inline_linetable	4 1 165 .Lfunc_begin0 .Lfunc_end0
	.p2align	2, 0x0
.Ltmp2320:
	.short	.Ltmp2322-.Ltmp2321             # Record length
.Ltmp2321:
	.short	4414                            # Record kind: S_LOCAL
	.long	4211                            # TypeIndex
	.short	0                               # Flags
	.asciz	"f"
	.p2align	2, 0x0
.Ltmp2322:
	.cv_def_range	 .Ltmp120 .Ltmp122 .Ltmp130 .Ltmp132, frame_ptr_rel, -48
	.short	.Ltmp2324-.Ltmp2323             # Record length
.Ltmp2323:
	.short	4414                            # Record kind: S_LOCAL
	.long	4211                            # TypeIndex
	.short	0                               # Flags
	.asciz	"c"
	.p2align	2, 0x0
.Ltmp2324:
	.cv_def_range	 .Ltmp120 .Ltmp124 .Ltmp130 .Ltmp138, frame_ptr_rel, 2112
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2326-.Ltmp2325             # Record length
.Ltmp2325:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4101                            # Inlinee type index
	.cv_inline_linetable	5 1 164 .Lfunc_begin0 .Lfunc_end0
	.p2align	2, 0x0
.Ltmp2326:
	.short	.Ltmp2328-.Ltmp2327             # Record length
.Ltmp2327:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	1                               # Flags
	.asciz	"threads"
	.p2align	2, 0x0
.Ltmp2328:
	.cv_def_range	 .Ltmp121 .Ltmp130, frame_ptr_rel, 2008
	.short	.Ltmp2330-.Ltmp2329             # Record length
.Ltmp2329:
	.short	4414                            # Record kind: S_LOCAL
	.long	4213                            # TypeIndex
	.short	0                               # Flags
	.asciz	"h"
	.p2align	2, 0x0
.Ltmp2330:
	.cv_def_range	 .Ltmp121 .Ltmp130, frame_ptr_rel, -48
	.short	.Ltmp2332-.Ltmp2331             # Record length
.Ltmp2331:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"i"                             # Name
	.p2align	2, 0x0
.Ltmp2332:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2334-.Ltmp2333             # Record length
.Ltmp2333:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4098                            # Inlinee type index
	.cv_inline_linetable	6 1 165 .Lfunc_begin0 .Lfunc_end0
	.p2align	2, 0x0
.Ltmp2334:
	.short	.Ltmp2336-.Ltmp2335             # Record length
.Ltmp2335:
	.short	4414                            # Record kind: S_LOCAL
	.long	4211                            # TypeIndex
	.short	0                               # Flags
	.asciz	"f"
	.p2align	2, 0x0
.Ltmp2336:
	.cv_def_range	 .Ltmp132 .Ltmp133, frame_ptr_rel, -48
	.short	.Ltmp2338-.Ltmp2337             # Record length
.Ltmp2337:
	.short	4414                            # Record kind: S_LOCAL
	.long	4211                            # TypeIndex
	.short	0                               # Flags
	.asciz	"c"
	.p2align	2, 0x0
.Ltmp2338:
	.cv_def_range	 .Ltmp131 .Ltmp138, frame_ptr_rel, 2112
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2340-.Ltmp2339             # Record length
.Ltmp2339:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4106                            # Inlinee type index
	.cv_inline_linetable	7 1 182 .Lfunc_begin0 .Lfunc_end0
	.p2align	2, 0x0
.Ltmp2340:
	.short	.Ltmp2342-.Ltmp2341             # Record length
.Ltmp2341:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2342:
	.cv_def_range	 .Ltmp148 .Ltmp151, frame_ptr_rel, 2048
	.cv_def_range	 .Ltmp151 .Ltmp151 .Ltmp159 .Ltmp164, reg, 329
	.short	.Ltmp2344-.Ltmp2343             # Record length
.Ltmp2343:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	257                             # Flags
	.asciz	"n"
	.p2align	2, 0x0
.Ltmp2344:
	.short	.Ltmp2346-.Ltmp2345             # Record length
.Ltmp2345:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x09, 0x80, 0x83, 0x03          # Value
	.byte	0x9d, 0x73, 0xb0, 0x0f
	.byte	0x65, 0x14
	.asciz	"h"                             # Name
	.p2align	2, 0x0
.Ltmp2346:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	2                               # Record length
	.short	4431                            # Record kind: S_PROC_ID_END
.Ltmp2242:
	.p2align	2, 0x0
	.cv_linetable	0, main, .Lfunc_end0
	.long	241                             # Symbol subsection for slurp
	.long	.Ltmp2348-.Ltmp2347             # Subsection size
.Ltmp2347:
	.short	.Ltmp2350-.Ltmp2349             # Record length
.Ltmp2349:
	.short	4422                            # Record kind: S_LPROC32_ID
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	0                               # PtrNext
	.long	.Lfunc_end1-slurp               # Code size
	.long	0                               # Offset after prologue
	.long	0                               # Offset before epilogue
	.long	4218                            # Function type index
	.secrel32	slurp                   # Function section relative address
	.secidx	slurp                           # Function section index
	.byte	129                             # Flags
	.asciz	"slurp"                         # Function name
	.p2align	2, 0x0
.Ltmp2350:
	.short	.Ltmp2352-.Ltmp2351             # Record length
.Ltmp2351:
	.short	4114                            # Record kind: S_FRAMEPROC
	.long	48                              # FrameSize
	.long	0                               # Padding
	.long	0                               # Offset of padding
	.long	40                              # Bytes of callee saved registers
	.long	0                               # Exception handler offset
	.short	0                               # Exception handler section
	.long	1220608                         # Flags (defines frame register)
	.p2align	2, 0x0
.Ltmp2352:
	.short	.Ltmp2354-.Ltmp2353             # Record length
.Ltmp2353:
	.short	4414                            # Record kind: S_LOCAL
	.long	4215                            # TypeIndex
	.short	1                               # Flags
	.asciz	"fn"
	.p2align	2, 0x0
.Ltmp2354:
	.cv_def_range	 .Lfunc_begin1 .Ltmp189, reg, 330
	.short	.Ltmp2356-.Ltmp2355             # Record length
.Ltmp2355:
	.short	4414                            # Record kind: S_LOCAL
	.long	1571                            # TypeIndex
	.short	1                               # Flags
	.asciz	"n"
	.p2align	2, 0x0
.Ltmp2356:
	.cv_def_range	 .Lfunc_begin1 .Ltmp188, reg, 331
	.cv_def_range	 .Ltmp188 .Ltmp202, reg, 332
	.short	.Ltmp2358-.Ltmp2357             # Record length
.Ltmp2357:
	.short	4414                            # Record kind: S_LOCAL
	.long	4200                            # TypeIndex
	.short	0                               # Flags
	.asciz	"f"
	.p2align	2, 0x0
.Ltmp2358:
	.cv_def_range	 .Ltmp189 .Ltmp191 .Ltmp198 .Ltmp199, reg, 328
	.cv_def_range	 .Ltmp191 .Ltmp198 .Ltmp199 .Ltmp201, reg, 333
	.short	.Ltmp2360-.Ltmp2359             # Record length
.Ltmp2359:
	.short	4414                            # Record kind: S_LOCAL
	.long	19                              # TypeIndex
	.short	0                               # Flags
	.asciz	"sz"
	.p2align	2, 0x0
.Ltmp2360:
	.cv_def_range	 .Ltmp192 .Ltmp198 .Ltmp199 .Ltmp201, reg, 329
	.short	.Ltmp2362-.Ltmp2361             # Record length
.Ltmp2361:
	.short	4359                            # Record kind: S_CONSTANT
	.long	1568                            # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"b"                             # Name
	.p2align	2, 0x0
.Ltmp2362:
	.short	2                               # Record length
	.short	4431                            # Record kind: S_PROC_ID_END
.Ltmp2348:
	.p2align	2, 0x0
	.cv_linetable	8, slurp, .Lfunc_end1
	.long	241                             # Symbol subsection for wthread
	.long	.Ltmp2364-.Ltmp2363             # Subsection size
.Ltmp2363:
	.short	.Ltmp2366-.Ltmp2365             # Record length
.Ltmp2365:
	.short	4422                            # Record kind: S_LPROC32_ID
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	0                               # PtrNext
	.long	.Lfunc_end2-wthread             # Code size
	.long	0                               # Offset after prologue
	.long	0                               # Offset before epilogue
	.long	4220                            # Function type index
	.secrel32	wthread                 # Function section relative address
	.secidx	wthread                         # Function section index
	.byte	129                             # Flags
	.asciz	"wthread"                       # Function name
	.p2align	2, 0x0
.Ltmp2366:
	.short	.Ltmp2368-.Ltmp2367             # Record length
.Ltmp2367:
	.short	4114                            # Record kind: S_FRAMEPROC
	.long	3808                            # FrameSize
	.long	0                               # Padding
	.long	0                               # Offset of padding
	.long	56                              # Bytes of callee saved registers
	.long	0                               # Exception handler offset
	.short	0                               # Exception handler section
	.long	1204224                         # Flags (defines frame register)
	.p2align	2, 0x0
.Ltmp2368:
	.short	.Ltmp2370-.Ltmp2369             # Record length
.Ltmp2369:
	.short	4456                            # Record kind: S_INLINEES
	.long	1                               # Count
	.long	4109                            # Inlinee
	.p2align	2, 0x0
.Ltmp2370:
	.short	.Ltmp2372-.Ltmp2371             # Record length
.Ltmp2371:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4109                            # Inlinee type index
	.cv_inline_linetable	10 1 148 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2372:
	.short	.Ltmp2374-.Ltmp2373             # Record length
.Ltmp2373:
	.short	4414                            # Record kind: S_LOCAL
	.long	4111                            # TypeIndex
	.short	0                               # Flags
	.asciz	"S"
	.p2align	2, 0x0
.Ltmp2374:
	.cv_def_range	 .Ltmp205 .Ltmp208, reg, 341
	.cv_def_range	 .Ltmp208 .Ltmp1286, frame_ptr_rel, 136
	.short	.Ltmp2376-.Ltmp2375             # Record length
.Ltmp2375:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	0                               # Flags
	.asciz	"off"
	.p2align	2, 0x0
.Ltmp2376:
	.cv_def_range	 .Ltmp209 .Ltmp212 .Ltmp217 .Ltmp237 .Ltmp247 .Ltmp294 .Ltmp357 .Ltmp373 .Ltmp415 .Ltmp419 .Ltmp566 .Ltmp574, reg, 329
	.short	.Ltmp2378-.Ltmp2377             # Record length
.Ltmp2377:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	0                               # Flags
	.asciz	"n"
	.p2align	2, 0x0
.Ltmp2378:
	.cv_def_range	 .Ltmp209 .Ltmp216 .Ltmp219 .Ltmp1286, frame_ptr_rel, 56
	.cv_def_range	 .Ltmp218 .Ltmp219, reg, 336
	.short	.Ltmp2380-.Ltmp2379             # Record length
.Ltmp2379:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	0                               # Flags
	.asciz	"j"
	.p2align	2, 0x0
.Ltmp2380:
	.cv_def_range	 .Ltmp215 .Ltmp216, reg, 333
	.short	.Ltmp2382-.Ltmp2381             # Record length
.Ltmp2381:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4137                            # Inlinee type index
	.cv_inline_linetable	11 1 122 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2382:
	.short	.Ltmp2384-.Ltmp2383             # Record length
.Ltmp2383:
	.short	4414                            # Record kind: S_LOCAL
	.long	4111                            # TypeIndex
	.short	1                               # Flags
	.asciz	"S"
	.p2align	2, 0x0
.Ltmp2384:
	.cv_def_range	 .Ltmp209 .Ltmp212 .Ltmp229 .Ltmp247 .Ltmp295 .Ltmp357 .Ltmp399 .Ltmp415 .Ltmp419 .Ltmp566 .Ltmp799 .Ltmp1286, reg_rel, 335, 0, 136
	.short	.Ltmp2386-.Ltmp2385             # Record length
.Ltmp2385:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"off"
	.p2align	2, 0x0
.Ltmp2386:
	.cv_def_range	 .Ltmp209 .Ltmp212 .Ltmp229 .Ltmp237, reg, 329
	.short	.Ltmp2388-.Ltmp2387             # Record length
.Ltmp2387:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"n"
	.p2align	2, 0x0
.Ltmp2388:
	.cv_def_range	 .Ltmp209 .Ltmp212 .Ltmp229 .Ltmp247 .Ltmp295 .Ltmp357 .Ltmp399 .Ltmp415 .Ltmp419 .Ltmp566 .Ltmp799 .Ltmp1286, reg_rel, 335, 0, 56
	.short	.Ltmp2390-.Ltmp2389             # Record length
.Ltmp2389:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	1                               # Flags
	.asciz	"out"
	.p2align	2, 0x0
.Ltmp2390:
	.cv_def_range	 .Ltmp209 .Ltmp211 .Ltmp229 .Ltmp236 .Ltmp409 .Ltmp413, reg, 328
	.cv_def_range	 .Ltmp236 .Ltmp247 .Ltmp295 .Ltmp357 .Ltmp399 .Ltmp409 .Ltmp419 .Ltmp566 .Ltmp799 .Ltmp1286, reg_rel, 335, 0, 72
	.short	.Ltmp2392-.Ltmp2391             # Record length
.Ltmp2391:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	0                               # Flags
	.asciz	"X"
	.p2align	2, 0x0
.Ltmp2392:
	.cv_def_range	 .Ltmp209 .Ltmp212 .Ltmp230 .Ltmp247 .Ltmp295 .Ltmp357 .Ltmp399 .Ltmp415 .Ltmp419 .Ltmp426 .Ltmp511 .Ltmp536, reg, 342
	.cv_def_range	 .Ltmp426 .Ltmp511 .Ltmp536 .Ltmp566 .Ltmp799 .Ltmp834 .Ltmp1282 .Ltmp1286, frame_ptr_rel, 320
	.short	.Ltmp2394-.Ltmp2393             # Record length
.Ltmp2393:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	0                               # Flags
	.asciz	"T"
	.p2align	2, 0x0
.Ltmp2394:
	.cv_def_range	 .Ltmp237 .Ltmp247, reg, 329
	.cv_def_range	 .Ltmp295 .Ltmp357 .Ltmp399 .Ltmp408 .Ltmp419 .Ltmp566 .Ltmp799 .Ltmp835 .Ltmp1282 .Ltmp1286, frame_ptr_rel, 192
	.short	.Ltmp2396-.Ltmp2395             # Record length
.Ltmp2395:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	0                               # Flags
	.asciz	"R"
	.p2align	2, 0x0
.Ltmp2396:
	.cv_def_range	 .Ltmp233 .Ltmp247 .Ltmp295 .Ltmp357 .Ltmp399 .Ltmp415 .Ltmp419 .Ltmp430, reg, 343
	.short	.Ltmp2398-.Ltmp2397             # Record length
.Ltmp2397:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x01, 0x00                      # Value
	.asciz	"kind"                          # Name
	.p2align	2, 0x0
.Ltmp2398:
	.short	.Ltmp2400-.Ltmp2399             # Record length
.Ltmp2399:
	.short	4359                            # Record kind: S_CONSTANT
	.long	117                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"r"                             # Name
	.p2align	2, 0x0
.Ltmp2400:
	.short	.Ltmp2402-.Ltmp2401             # Record length
.Ltmp2401:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"i"                             # Name
	.p2align	2, 0x0
.Ltmp2402:
	.short	.Ltmp2404-.Ltmp2403             # Record length
.Ltmp2403:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"u"
	.p2align	2, 0x0
.Ltmp2404:
	.cv_def_range	 .Ltmp242 .Ltmp244, reg, 361
	.cv_def_range	 .Ltmp304 .Ltmp327, reg, 363
	.short	.Ltmp2406-.Ltmp2405             # Record length
.Ltmp2405:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4147                            # Inlinee type index
	.cv_inline_linetable	15 1 106 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2406:
	.short	.Ltmp2408-.Ltmp2407             # Record length
.Ltmp2407:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"u"
	.p2align	2, 0x0
.Ltmp2408:
	.cv_def_range	 .Ltmp295 .Ltmp300 .Ltmp335 .Ltmp353, reg, 23
	.short	.Ltmp2410-.Ltmp2409             # Record length
.Ltmp2409:
	.short	4414                            # Record kind: S_LOCAL
	.long	1569                            # TypeIndex
	.short	257                             # Flags
	.asciz	"h"
	.p2align	2, 0x0
.Ltmp2410:
	.short	.Ltmp2412-.Ltmp2411             # Record length
.Ltmp2411:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp2412:
	.cv_def_range	 .Ltmp295 .Ltmp297 .Ltmp336 .Ltmp342 .Ltmp343 .Ltmp345 .Ltmp347 .Ltmp355, reg, 361
	.short	.Ltmp2414-.Ltmp2413             # Record length
.Ltmp2413:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp2414:
	.short	.Ltmp2416-.Ltmp2415             # Record length
.Ltmp2415:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp2416:
	.cv_def_range	 .Ltmp295 .Ltmp299 .Ltmp338 .Ltmp346 .Ltmp347 .Ltmp352, reg, 362
	.short	.Ltmp2418-.Ltmp2417             # Record length
.Ltmp2417:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"sh"
	.p2align	2, 0x0
.Ltmp2418:
	.cv_def_range	 .Ltmp351 .Ltmp357, reg, 363
	.short	.Ltmp2420-.Ltmp2419             # Record length
.Ltmp2419:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2420:
	.cv_def_range	 .Ltmp352 .Ltmp356, reg, 362
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2422-.Ltmp2421             # Record length
.Ltmp2421:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4147                            # Inlinee type index
	.cv_inline_linetable	16 1 106 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2422:
	.short	.Ltmp2424-.Ltmp2423             # Record length
.Ltmp2423:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"u"
	.p2align	2, 0x0
.Ltmp2424:
	.cv_def_range	 .Ltmp304 .Ltmp327, reg, 363
	.short	.Ltmp2426-.Ltmp2425             # Record length
.Ltmp2425:
	.short	4414                            # Record kind: S_LOCAL
	.long	1569                            # TypeIndex
	.short	257                             # Flags
	.asciz	"h"
	.p2align	2, 0x0
.Ltmp2426:
	.short	.Ltmp2428-.Ltmp2427             # Record length
.Ltmp2427:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp2428:
	.cv_def_range	 .Ltmp305 .Ltmp311 .Ltmp312 .Ltmp314 .Ltmp316 .Ltmp319 .Ltmp322 .Ltmp329, reg, 360
	.short	.Ltmp2430-.Ltmp2429             # Record length
.Ltmp2429:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp2430:
	.short	.Ltmp2432-.Ltmp2431             # Record length
.Ltmp2431:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp2432:
	.cv_def_range	 .Ltmp307 .Ltmp315 .Ltmp316 .Ltmp321 .Ltmp322 .Ltmp326, reg, 361
	.short	.Ltmp2434-.Ltmp2433             # Record length
.Ltmp2433:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"sh"
	.p2align	2, 0x0
.Ltmp2434:
	.cv_def_range	 .Ltmp325 .Ltmp331, reg, 362
	.short	.Ltmp2436-.Ltmp2435             # Record length
.Ltmp2435:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2436:
	.cv_def_range	 .Ltmp326 .Ltmp330, reg, 361
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2438-.Ltmp2437             # Record length
.Ltmp2437:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4153                            # Inlinee type index
	.cv_inline_linetable	18 2 30 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2438:
	.short	.Ltmp2440-.Ltmp2439             # Record length
.Ltmp2439:
	.short	4414                            # Record kind: S_LOCAL
	.long	4111                            # TypeIndex
	.short	1                               # Flags
	.asciz	"S"
	.p2align	2, 0x0
.Ltmp2440:
	.cv_def_range	 .Ltmp399 .Ltmp407 .Ltmp419 .Ltmp566 .Ltmp799 .Ltmp1286, reg_rel, 335, 0, 136
	.short	.Ltmp2442-.Ltmp2441             # Record length
.Ltmp2441:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"T"
	.p2align	2, 0x0
.Ltmp2442:
	.cv_def_range	 .Ltmp399 .Ltmp407 .Ltmp419 .Ltmp566 .Ltmp799 .Ltmp835 .Ltmp1282 .Ltmp1286, reg_rel, 335, 0, 192
	.short	.Ltmp2444-.Ltmp2443             # Record length
.Ltmp2443:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"R"
	.p2align	2, 0x0
.Ltmp2444:
	.cv_def_range	 .Ltmp399 .Ltmp407 .Ltmp419 .Ltmp430, reg, 343
	.short	.Ltmp2446-.Ltmp2445             # Record length
.Ltmp2445:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"X"
	.p2align	2, 0x0
.Ltmp2446:
	.cv_def_range	 .Ltmp399 .Ltmp407 .Ltmp419 .Ltmp426 .Ltmp511 .Ltmp536, reg, 342
	.cv_def_range	 .Ltmp426 .Ltmp511 .Ltmp536 .Ltmp566 .Ltmp799 .Ltmp834 .Ltmp1282 .Ltmp1286, reg_rel, 335, 0, 320
	.short	.Ltmp2448-.Ltmp2447             # Record length
.Ltmp2447:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"n"
	.p2align	2, 0x0
.Ltmp2448:
	.cv_def_range	 .Ltmp399 .Ltmp407 .Ltmp419 .Ltmp566 .Ltmp799 .Ltmp1286, reg_rel, 335, 0, 56
	.short	.Ltmp2450-.Ltmp2449             # Record length
.Ltmp2449:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	1                               # Flags
	.asciz	"out"
	.p2align	2, 0x0
.Ltmp2450:
	.cv_def_range	 .Ltmp399 .Ltmp407 .Ltmp419 .Ltmp566 .Ltmp799 .Ltmp1286, reg_rel, 335, 0, 72
	.short	.Ltmp2452-.Ltmp2451             # Record length
.Ltmp2451:
	.short	4414                            # Record kind: S_LOCAL
	.long	4221                            # TypeIndex
	.short	0                               # Flags
	.asciz	"f"
	.p2align	2, 0x0
.Ltmp2452:
	.cv_def_range	 .Ltmp399 .Ltmp407 .Ltmp419 .Ltmp566 .Ltmp799 .Ltmp1286, frame_ptr_rel, 544
	.short	.Ltmp2454-.Ltmp2453             # Record length
.Ltmp2453:
	.short	4414                            # Record kind: S_LOCAL
	.long	4222                            # TypeIndex
	.short	0                               # Flags
	.asciz	"map"
	.p2align	2, 0x0
.Ltmp2454:
	.cv_def_range	 .Ltmp399 .Ltmp407 .Ltmp419 .Ltmp566 .Ltmp799 .Ltmp1286, frame_ptr_rel, 1056
	.short	.Ltmp2456-.Ltmp2455             # Record length
.Ltmp2455:
	.short	4414                            # Record kind: S_LOCAL
	.long	4223                            # TypeIndex
	.short	0                               # Flags
	.asciz	"tot"
	.p2align	2, 0x0
.Ltmp2456:
	.cv_def_range	 .Ltmp537 .Ltmp566 .Ltmp799 .Ltmp828 .Ltmp1285 .Ltmp1286, frame_ptr_rel, 1584
	.short	.Ltmp2458-.Ltmp2457             # Record length
.Ltmp2457:
	.short	4414                            # Record kind: S_LOCAL
	.long	4224                            # TypeIndex
	.short	0                               # Flags
	.asciz	"own"
	.p2align	2, 0x0
.Ltmp2458:
	.cv_def_range	 .Ltmp537 .Ltmp566 .Ltmp799 .Ltmp828 .Ltmp1285 .Ltmp1286, frame_ptr_rel, 1456
	.short	.Ltmp2460-.Ltmp2459             # Record length
.Ltmp2459:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"o"                             # Name
	.p2align	2, 0x0
.Ltmp2460:
	.short	.Ltmp2462-.Ltmp2461             # Record length
.Ltmp2461:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"rawlen"                        # Name
	.p2align	2, 0x0
.Ltmp2462:
	.short	.Ltmp2464-.Ltmp2463             # Record length
.Ltmp2463:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x01, 0x00                      # Value
	.asciz	"mode"                          # Name
	.p2align	2, 0x0
.Ltmp2464:
	.short	.Ltmp2466-.Ltmp2465             # Record length
.Ltmp2465:
	.short	4414                            # Record kind: S_LOCAL
	.long	4141                            # TypeIndex
	.short	0                               # Flags
	.asciz	"raw"
	.p2align	2, 0x0
.Ltmp2466:
	.cv_def_range	 .Ltmp400 .Ltmp401 .Ltmp420 .Ltmp421, reg, 328
	.cv_def_range	 .Ltmp401 .Ltmp407 .Ltmp421 .Ltmp566 .Ltmp799 .Ltmp1286, frame_ptr_rel, 120
	.short	.Ltmp2468-.Ltmp2467             # Record length
.Ltmp2467:
	.short	4414                            # Record kind: S_LOCAL
	.long	4141                            # TypeIndex
	.short	0                               # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp2468:
	.cv_def_range	 .Ltmp402 .Ltmp403 .Ltmp422 .Ltmp423, reg, 328
	.cv_def_range	 .Ltmp403 .Ltmp407 .Ltmp423 .Ltmp566 .Ltmp799 .Ltmp1286, frame_ptr_rel, 104
	.short	.Ltmp2470-.Ltmp2469             # Record length
.Ltmp2469:
	.short	4414                            # Record kind: S_LOCAL
	.long	4141                            # TypeIndex
	.short	0                               # Flags
	.asciz	"cx"
	.p2align	2, 0x0
.Ltmp2470:
	.cv_def_range	 .Ltmp404 .Ltmp405 .Ltmp424 .Ltmp429, reg, 328
	.cv_def_range	 .Ltmp405 .Ltmp407 .Ltmp425 .Ltmp425, frame_ptr_rel, 96
	.short	.Ltmp2472-.Ltmp2471             # Record length
.Ltmp2471:
	.short	4359                            # Record kind: S_CONSTANT
	.long	33                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"used"                          # Name
	.p2align	2, 0x0
.Ltmp2472:
	.short	.Ltmp2474-.Ltmp2473             # Record length
.Ltmp2473:
	.short	4414                            # Record kind: S_LOCAL
	.long	4225                            # TypeIndex
	.short	0                               # Flags
	.asciz	"x"
	.p2align	2, 0x0
.Ltmp2474:
	.cv_def_range	 .Ltmp1168 .Ltmp1224, reg_rel, 335, 193, 1596
	.cv_def_range	 .Ltmp1268 .Ltmp1271, reg_rel, 335, 1, 1584
	.cv_def_range	 .Ltmp1271 .Ltmp1282, frame_ptr_rel, 1584
	.short	.Ltmp2476-.Ltmp2475             # Record length
.Ltmp2475:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"acc"                           # Name
	.p2align	2, 0x0
.Ltmp2476:
	.short	.Ltmp2478-.Ltmp2477             # Record length
.Ltmp2477:
	.short	4359                            # Record kind: S_CONSTANT
	.long	117                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"nb"                            # Name
	.p2align	2, 0x0
.Ltmp2478:
	.short	.Ltmp2480-.Ltmp2479             # Record length
.Ltmp2479:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"pos"                           # Name
	.p2align	2, 0x0
.Ltmp2480:
	.short	.Ltmp2482-.Ltmp2481             # Record length
.Ltmp2481:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"cd"                            # Name
	.p2align	2, 0x0
.Ltmp2482:
	.short	.Ltmp2484-.Ltmp2483             # Record length
.Ltmp2483:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"cs"                            # Name
	.p2align	2, 0x0
.Ltmp2484:
	.short	.Ltmp2486-.Ltmp2485             # Record length
.Ltmp2485:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	256                             # Flags
	.asciz	"nsc"
	.p2align	2, 0x0
.Ltmp2486:
	.short	.Ltmp2488-.Ltmp2487             # Record length
.Ltmp2487:
	.short	4414                            # Record kind: S_LOCAL
	.long	4226                            # TypeIndex
	.short	0                               # Flags
	.asciz	"hd"
	.p2align	2, 0x0
.Ltmp2488:
	.cv_def_range	 .Ltmp425 .Ltmp510, frame_ptr_rel, 136
	.short	.Ltmp2490-.Ltmp2489             # Record length
.Ltmp2489:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"i"                             # Name
	.p2align	2, 0x0
.Ltmp2490:
	.short	.Ltmp2492-.Ltmp2491             # Record length
.Ltmp2491:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp2492:
	.cv_def_range	 .Ltmp432 .Ltmp434, reg, 19
	.short	.Ltmp2494-.Ltmp2493             # Record length
.Ltmp2493:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"r"
	.p2align	2, 0x0
.Ltmp2494:
	.cv_def_range	 .Ltmp433 .Ltmp440, reg, 360
	.short	.Ltmp2496-.Ltmp2495             # Record length
.Ltmp2495:
	.short	4414                            # Record kind: S_LOCAL
	.long	19                              # TypeIndex
	.short	0                               # Flags
	.asciz	"d"
	.p2align	2, 0x0
.Ltmp2496:
	.cv_def_range	 .Ltmp436 .Ltmp437, reg, 331
	.short	.Ltmp2498-.Ltmp2497             # Record length
.Ltmp2497:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	0                               # Flags
	.asciz	"z"
	.p2align	2, 0x0
.Ltmp2498:
	.cv_def_range	 .Ltmp438 .Ltmp442, reg, 331
	.short	.Ltmp2500-.Ltmp2499             # Record length
.Ltmp2499:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"L"
	.p2align	2, 0x0
.Ltmp2500:
	.cv_def_range	 .Ltmp439 .Ltmp450, reg, 363
	.short	.Ltmp2502-.Ltmp2501             # Record length
.Ltmp2501:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp2502:
	.short	.Ltmp2504-.Ltmp2503             # Record length
.Ltmp2503:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"len"
	.p2align	2, 0x0
.Ltmp2504:
	.cv_def_range	 .Ltmp441 .Ltmp444, reg, 361
	.short	.Ltmp2506-.Ltmp2505             # Record length
.Ltmp2505:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"c"                             # Name
	.p2align	2, 0x0
.Ltmp2506:
	.short	.Ltmp2508-.Ltmp2507             # Record length
.Ltmp2507:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"s"                             # Name
	.p2align	2, 0x0
.Ltmp2508:
	.short	.Ltmp2510-.Ltmp2509             # Record length
.Ltmp2509:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp2510:
	.cv_def_range	 .Ltmp512 .Ltmp515 .Ltmp522 .Ltmp525, reg, 360
	.short	.Ltmp2512-.Ltmp2511             # Record length
.Ltmp2511:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"cc"
	.p2align	2, 0x0
.Ltmp2512:
	.cv_def_range	 .Ltmp514 .Ltmp518, reg, 19
	.short	.Ltmp2514-.Ltmp2513             # Record length
.Ltmp2513:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp2514:
	.short	.Ltmp2516-.Ltmp2515             # Record length
.Ltmp2515:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2516:
	.cv_def_range	 .Ltmp516 .Ltmp521, reg, 361
	.short	.Ltmp2518-.Ltmp2517             # Record length
.Ltmp2517:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x40, 0x00                      # Value
	.asciz	"l"                             # Name
	.p2align	2, 0x0
.Ltmp2518:
	.short	.Ltmp2520-.Ltmp2519             # Record length
.Ltmp2519:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x40, 0x00                      # Value
	.asciz	"nctx"                          # Name
	.p2align	2, 0x0
.Ltmp2520:
	.short	.Ltmp2522-.Ltmp2521             # Record length
.Ltmp2521:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x01, 0x00                      # Value
	.asciz	"up"                            # Name
	.p2align	2, 0x0
.Ltmp2522:
	.short	.Ltmp2524-.Ltmp2523             # Record length
.Ltmp2523:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"k"
	.p2align	2, 0x0
.Ltmp2524:
	.cv_def_range	 .Ltmp548 .Ltmp565 .Ltmp799 .Ltmp802, reg, 332
	.short	.Ltmp2526-.Ltmp2525             # Record length
.Ltmp2525:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"best"
	.p2align	2, 0x0
.Ltmp2526:
	.cv_def_range	 .Ltmp550 .Ltmp555 .Ltmp556 .Ltmp561, reg, 17
	.cv_def_range	 .Ltmp555 .Ltmp556, reg, 330
	.short	.Ltmp2528-.Ltmp2527             # Record length
.Ltmp2527:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x1f, 0x00                      # Value
	.asciz	"ncls"                          # Name
	.p2align	2, 0x0
.Ltmp2528:
	.short	.Ltmp2530-.Ltmp2529             # Record length
.Ltmp2529:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"j"                             # Name
	.p2align	2, 0x0
.Ltmp2530:
	.short	.Ltmp2532-.Ltmp2531             # Record length
.Ltmp2531:
	.short	4359                            # Record kind: S_CONSTANT
	.long	33                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"k"                             # Name
	.p2align	2, 0x0
.Ltmp2532:
	.short	.Ltmp2534-.Ltmp2533             # Record length
.Ltmp2533:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	256                             # Flags
	.asciz	"kp"
	.p2align	2, 0x0
.Ltmp2534:
	.short	.Ltmp2536-.Ltmp2535             # Record length
.Ltmp2535:
	.short	4414                            # Record kind: S_LOCAL
	.long	4184                            # TypeIndex
	.short	0                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2536:
	.cv_def_range	 .Ltmp1164 .Ltmp1278, reg, 331
	.short	.Ltmp2538-.Ltmp2537             # Record length
.Ltmp2537:
	.short	4359                            # Record kind: S_CONSTANT
	.long	117                             # Type
	.byte	0x03, 0x80, 0x00, 0x80          # Value
	.byte	0x00, 0x00
	.asciz	"x0"                            # Name
	.p2align	2, 0x0
.Ltmp2538:
	.short	.Ltmp2540-.Ltmp2539             # Record length
.Ltmp2539:
	.short	4359                            # Record kind: S_CONSTANT
	.long	117                             # Type
	.byte	0x03, 0x80, 0x00, 0x80          # Value
	.byte	0x00, 0x00
	.asciz	"x1"                            # Name
	.p2align	2, 0x0
.Ltmp2540:
	.short	.Ltmp2542-.Ltmp2541             # Record length
.Ltmp2541:
	.short	4359                            # Record kind: S_CONSTANT
	.long	117                             # Type
	.byte	0x03, 0x80, 0x00, 0x80          # Value
	.byte	0x00, 0x00
	.asciz	"x2"                            # Name
	.p2align	2, 0x0
.Ltmp2542:
	.short	.Ltmp2544-.Ltmp2543             # Record length
.Ltmp2543:
	.short	4359                            # Record kind: S_CONSTANT
	.long	117                             # Type
	.byte	0x03, 0x80, 0x00, 0x80          # Value
	.byte	0x00, 0x00
	.asciz	"x3"                            # Name
	.p2align	2, 0x0
.Ltmp2544:
	.short	.Ltmp2546-.Ltmp2545             # Record length
.Ltmp2545:
	.short	4414                            # Record kind: S_LOCAL
	.long	4228                            # TypeIndex
	.short	0                               # Flags
	.asciz	"en"
	.p2align	2, 0x0
.Ltmp2546:
	.cv_def_range	 .Ltmp1164 .Ltmp1282, frame_ptr_rel, 264
	.short	.Ltmp2548-.Ltmp2547             # Record length
.Ltmp2547:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"len"
	.p2align	2, 0x0
.Ltmp2548:
	.cv_def_range	 .Ltmp1274 .Ltmp1278, reg, 17
	.cv_def_range	 .Ltmp1278 .Ltmp1280, reg, 24
	.short	.Ltmp2550-.Ltmp2549             # Record length
.Ltmp2549:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4155                            # Inlinee type index
	.cv_inline_linetable	19 2 24 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2550:
	.short	.Ltmp2552-.Ltmp2551             # Record length
.Ltmp2551:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2552:
	.cv_def_range	 .Ltmp431 .Ltmp450, reg_rel, 335, 0, 192
	.short	.Ltmp2554-.Ltmp2553             # Record length
.Ltmp2553:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp2554:
	.cv_def_range	 .Ltmp431 .Ltmp449, reg, 332
	.short	.Ltmp2556-.Ltmp2555             # Record length
.Ltmp2555:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2556:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2558-.Ltmp2557             # Record length
.Ltmp2557:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4155                            # Inlinee type index
	.cv_inline_linetable	20 2 24 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2558:
	.short	.Ltmp2560-.Ltmp2559             # Record length
.Ltmp2559:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2560:
	.short	.Ltmp2562-.Ltmp2561             # Record length
.Ltmp2561:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp2562:
	.cv_def_range	 .Ltmp432 .Ltmp449, reg, 332
	.short	.Ltmp2564-.Ltmp2563             # Record length
.Ltmp2563:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2564:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2566-.Ltmp2565             # Record length
.Ltmp2565:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4158                            # Inlinee type index
	.cv_inline_linetable	21 2 27 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2566:
	.short	.Ltmp2568-.Ltmp2567             # Record length
.Ltmp2567:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"u"
	.p2align	2, 0x0
.Ltmp2568:
	.cv_def_range	 .Ltmp433 .Ltmp434, reg, 19
	.short	.Ltmp2570-.Ltmp2569             # Record length
.Ltmp2569:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp2570:
	.cv_def_range	 .Ltmp433 .Ltmp434, reg, 19
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2572-.Ltmp2571             # Record length
.Ltmp2571:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4158                            # Inlinee type index
	.cv_inline_linetable	22 2 27 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2572:
	.short	.Ltmp2574-.Ltmp2573             # Record length
.Ltmp2573:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"u"
	.p2align	2, 0x0
.Ltmp2574:
	.cv_def_range	 .Ltmp434 .Ltmp440, reg, 360
	.short	.Ltmp2576-.Ltmp2575             # Record length
.Ltmp2575:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp2576:
	.cv_def_range	 .Ltmp434 .Ltmp440, reg, 360
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2578-.Ltmp2577             # Record length
.Ltmp2577:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4155                            # Inlinee type index
	.cv_inline_linetable	23 2 24 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2578:
	.short	.Ltmp2580-.Ltmp2579             # Record length
.Ltmp2579:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2580:
	.cv_def_range	 .Ltmp461 .Ltmp464, reg_rel, 335, 0, 192
	.short	.Ltmp2582-.Ltmp2581             # Record length
.Ltmp2581:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp2582:
	.cv_def_range	 .Ltmp461 .Ltmp463, reg, 328
	.short	.Ltmp2584-.Ltmp2583             # Record length
.Ltmp2583:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2584:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2586-.Ltmp2585             # Record length
.Ltmp2585:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4163                            # Inlinee type index
	.cv_inline_linetable	24 1 90 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2586:
	.short	.Ltmp2588-.Ltmp2587             # Record length
.Ltmp2587:
	.short	4414                            # Record kind: S_LOCAL
	.long	4160                            # TypeIndex
	.short	257                             # Flags
	.asciz	"h"
	.p2align	2, 0x0
.Ltmp2588:
	.short	.Ltmp2590-.Ltmp2589             # Record length
.Ltmp2589:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	257                             # Flags
	.asciz	"ns"
	.p2align	2, 0x0
.Ltmp2590:
	.short	.Ltmp2592-.Ltmp2591             # Record length
.Ltmp2591:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"t"                             # Name
	.p2align	2, 0x0
.Ltmp2592:
	.short	.Ltmp2594-.Ltmp2593             # Record length
.Ltmp2593:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"b"                             # Name
	.p2align	2, 0x0
.Ltmp2594:
	.short	.Ltmp2596-.Ltmp2595             # Record length
.Ltmp2595:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"s"                             # Name
	.p2align	2, 0x0
.Ltmp2596:
	.short	.Ltmp2598-.Ltmp2597             # Record length
.Ltmp2597:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp2598:
	.cv_def_range	 .Ltmp481 .Ltmp487, reg, 367
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2600-.Ltmp2599             # Record length
.Ltmp2599:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4163                            # Inlinee type index
	.cv_inline_linetable	25 1 90 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2600:
	.short	.Ltmp2602-.Ltmp2601             # Record length
.Ltmp2601:
	.short	4414                            # Record kind: S_LOCAL
	.long	4160                            # TypeIndex
	.short	257                             # Flags
	.asciz	"h"
	.p2align	2, 0x0
.Ltmp2602:
	.short	.Ltmp2604-.Ltmp2603             # Record length
.Ltmp2603:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	257                             # Flags
	.asciz	"ns"
	.p2align	2, 0x0
.Ltmp2604:
	.short	.Ltmp2606-.Ltmp2605             # Record length
.Ltmp2605:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"t"                             # Name
	.p2align	2, 0x0
.Ltmp2606:
	.short	.Ltmp2608-.Ltmp2607             # Record length
.Ltmp2607:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"b"                             # Name
	.p2align	2, 0x0
.Ltmp2608:
	.short	.Ltmp2610-.Ltmp2609             # Record length
.Ltmp2609:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"s"                             # Name
	.p2align	2, 0x0
.Ltmp2610:
	.short	.Ltmp2612-.Ltmp2611             # Record length
.Ltmp2611:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp2612:
	.cv_def_range	 .Ltmp494 .Ltmp500, reg, 367
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2614-.Ltmp2613             # Record length
.Ltmp2613:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4155                            # Inlinee type index
	.cv_inline_linetable	26 2 24 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2614:
	.short	.Ltmp2616-.Ltmp2615             # Record length
.Ltmp2615:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2616:
	.cv_def_range	 .Ltmp521 .Ltmp524, reg_rel, 335, 0, 192
	.short	.Ltmp2618-.Ltmp2617             # Record length
.Ltmp2617:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp2618:
	.cv_def_range	 .Ltmp521 .Ltmp524, reg, 330
	.short	.Ltmp2620-.Ltmp2619             # Record length
.Ltmp2619:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2620:
	.cv_def_range	 .Ltmp522 .Ltmp524, reg, 360
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2622-.Ltmp2621             # Record length
.Ltmp2621:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4178                            # Inlinee type index
	.cv_inline_linetable	42 1 42 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2622:
	.short	.Ltmp2624-.Ltmp2623             # Record length
.Ltmp2623:
	.short	4414                            # Record kind: S_LOCAL
	.long	4160                            # TypeIndex
	.short	1                               # Flags
	.asciz	"h"
	.p2align	2, 0x0
.Ltmp2624:
	.cv_def_range	 .Ltmp845 .Ltmp1105 .Ltmp1125 .Ltmp1126, reg, 341
	.short	.Ltmp2626-.Ltmp2625             # Record length
.Ltmp2625:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	1                               # Flags
	.asciz	"ns"
	.p2align	2, 0x0
.Ltmp2626:
	.cv_def_range	 .Ltmp845 .Ltmp1129, reg, 336
	.short	.Ltmp2628-.Ltmp2627             # Record length
.Ltmp2627:
	.short	4414                            # Record kind: S_LOCAL
	.long	1569                            # TypeIndex
	.short	257                             # Flags
	.asciz	"f"
	.p2align	2, 0x0
.Ltmp2628:
	.short	.Ltmp2630-.Ltmp2629             # Record length
.Ltmp2629:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"tot"                           # Name
	.p2align	2, 0x0
.Ltmp2630:
	.short	.Ltmp2632-.Ltmp2631             # Record length
.Ltmp2631:
	.short	4359                            # Record kind: S_CONSTANT
	.long	18                              # Type
	.byte	0x00, 0x08                      # Value
	.asciz	"sum"                           # Name
	.p2align	2, 0x0
.Ltmp2632:
	.short	.Ltmp2634-.Ltmp2633             # Record length
.Ltmp2633:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"s"                             # Name
	.p2align	2, 0x0
.Ltmp2634:
	.short	.Ltmp2636-.Ltmp2635             # Record length
.Ltmp2635:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"best"
	.p2align	2, 0x0
.Ltmp2636:
	.cv_def_range	 .Ltmp1109 .Ltmp1114 .Ltmp1115 .Ltmp1121 .Ltmp1127 .Ltmp1128, reg, 19
	.cv_def_range	 .Ltmp1114 .Ltmp1115, reg, 337
	.short	.Ltmp2638-.Ltmp2637             # Record length
.Ltmp2637:
	.short	4414                            # Record kind: S_LOCAL
	.long	18                              # TypeIndex
	.short	0                               # Flags
	.asciz	"d"
	.p2align	2, 0x0
.Ltmp2638:
	.cv_def_range	 .Ltmp1120 .Ltmp1123, reg, 18
	.cv_def_range	 .Ltmp1123 .Ltmp1125, reg, 362
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2640-.Ltmp2639             # Record length
.Ltmp2639:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4183                            # Inlinee type index
	.cv_inline_linetable	43 1 56 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2640:
	.short	.Ltmp2642-.Ltmp2641             # Record length
.Ltmp2641:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp2642:
	.cv_def_range	 .Ltmp1130 .Ltmp1147, reg, 330
	.short	.Ltmp2644-.Ltmp2643             # Record length
.Ltmp2643:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"cum"
	.p2align	2, 0x0
.Ltmp2644:
	.cv_def_range	 .Ltmp1130 .Ltmp1147, reg, 361
	.short	.Ltmp2646-.Ltmp2645             # Record length
.Ltmp2645:
	.short	4414                            # Record kind: S_LOCAL
	.long	4229                            # TypeIndex
	.short	0                               # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp2646:
	.cv_def_range	 .Ltmp1130 .Ltmp1132 .Ltmp1138 .Ltmp1147, reg, 339
	.short	.Ltmp2648-.Ltmp2647             # Record length
.Ltmp2647:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"fr"
	.p2align	2, 0x0
.Ltmp2648:
	.cv_def_range	 .Ltmp1130 .Ltmp1135 .Ltmp1136 .Ltmp1144, reg, 362
	.cv_def_range	 .Ltmp1144 .Ltmp1147, reg, 24
	.short	.Ltmp2650-.Ltmp2649             # Record length
.Ltmp2649:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"sh"
	.p2align	2, 0x0
.Ltmp2650:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2652-.Ltmp2651             # Record length
.Ltmp2651:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4190                            # Inlinee type index
	.cv_inline_linetable	44 1 70 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2652:
	.short	.Ltmp2654-.Ltmp2653             # Record length
.Ltmp2653:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2654:
	.cv_def_range	 .Ltmp1169 .Ltmp1176 .Ltmp1183 .Ltmp1191 .Ltmp1198 .Ltmp1206, reg, 363
	.cv_def_range	 .Ltmp1213 .Ltmp1221, reg, 361
	.short	.Ltmp2656-.Ltmp2655             # Record length
.Ltmp2655:
	.short	4414                            # Record kind: S_LOCAL
	.long	4185                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2656:
	.short	.Ltmp2658-.Ltmp2657             # Record length
.Ltmp2657:
	.short	4414                            # Record kind: S_LOCAL
	.long	4187                            # TypeIndex
	.short	257                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp2658:
	.short	.Ltmp2660-.Ltmp2659             # Record length
.Ltmp2659:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp2660:
	.short	.Ltmp2662-.Ltmp2661             # Record length
.Ltmp2661:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"q"
	.p2align	2, 0x0
.Ltmp2662:
	.cv_def_range	 .Ltmp1175 .Ltmp1185 .Ltmp1190 .Ltmp1200 .Ltmp1205 .Ltmp1216, reg, 23
	.cv_def_range	 .Ltmp1220 .Ltmp1223, reg, 363
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2664-.Ltmp2663             # Record length
.Ltmp2663:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4190                            # Inlinee type index
	.cv_inline_linetable	45 1 70 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2664:
	.short	.Ltmp2666-.Ltmp2665             # Record length
.Ltmp2665:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2666:
	.cv_def_range	 .Ltmp1227 .Ltmp1231, reg, 361
	.cv_def_range	 .Ltmp1231 .Ltmp1234, reg, 23
	.short	.Ltmp2668-.Ltmp2667             # Record length
.Ltmp2667:
	.short	4414                            # Record kind: S_LOCAL
	.long	4185                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2668:
	.short	.Ltmp2670-.Ltmp2669             # Record length
.Ltmp2669:
	.short	4414                            # Record kind: S_LOCAL
	.long	4187                            # TypeIndex
	.short	257                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp2670:
	.short	.Ltmp2672-.Ltmp2671             # Record length
.Ltmp2671:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp2672:
	.short	.Ltmp2674-.Ltmp2673             # Record length
.Ltmp2673:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"q"
	.p2align	2, 0x0
.Ltmp2674:
	.cv_def_range	 .Ltmp1233 .Ltmp1238, reg, 24
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2676-.Ltmp2675             # Record length
.Ltmp2675:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4190                            # Inlinee type index
	.cv_inline_linetable	46 1 70 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2676:
	.short	.Ltmp2678-.Ltmp2677             # Record length
.Ltmp2677:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2678:
	.cv_def_range	 .Ltmp1236 .Ltmp1241, reg, 360
	.cv_def_range	 .Ltmp1241 .Ltmp1244, reg, 23
	.short	.Ltmp2680-.Ltmp2679             # Record length
.Ltmp2679:
	.short	4414                            # Record kind: S_LOCAL
	.long	4185                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2680:
	.short	.Ltmp2682-.Ltmp2681             # Record length
.Ltmp2681:
	.short	4414                            # Record kind: S_LOCAL
	.long	4187                            # TypeIndex
	.short	257                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp2682:
	.short	.Ltmp2684-.Ltmp2683             # Record length
.Ltmp2683:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp2684:
	.short	.Ltmp2686-.Ltmp2685             # Record length
.Ltmp2685:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"q"
	.p2align	2, 0x0
.Ltmp2686:
	.cv_def_range	 .Ltmp1243 .Ltmp1248, reg, 24
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2688-.Ltmp2687             # Record length
.Ltmp2687:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4190                            # Inlinee type index
	.cv_inline_linetable	47 1 70 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2688:
	.short	.Ltmp2690-.Ltmp2689             # Record length
.Ltmp2689:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2690:
	.cv_def_range	 .Ltmp1246 .Ltmp1251, reg, 18
	.cv_def_range	 .Ltmp1251 .Ltmp1254, reg, 23
	.short	.Ltmp2692-.Ltmp2691             # Record length
.Ltmp2691:
	.short	4414                            # Record kind: S_LOCAL
	.long	4185                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2692:
	.short	.Ltmp2694-.Ltmp2693             # Record length
.Ltmp2693:
	.short	4414                            # Record kind: S_LOCAL
	.long	4187                            # TypeIndex
	.short	257                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp2694:
	.short	.Ltmp2696-.Ltmp2695             # Record length
.Ltmp2695:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp2696:
	.short	.Ltmp2698-.Ltmp2697             # Record length
.Ltmp2697:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"q"
	.p2align	2, 0x0
.Ltmp2698:
	.cv_def_range	 .Ltmp1253 .Ltmp1258, reg, 24
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2700-.Ltmp2699             # Record length
.Ltmp2699:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4190                            # Inlinee type index
	.cv_inline_linetable	48 1 70 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2700:
	.short	.Ltmp2702-.Ltmp2701             # Record length
.Ltmp2701:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2702:
	.cv_def_range	 .Ltmp1256 .Ltmp1261, reg, 17
	.cv_def_range	 .Ltmp1261 .Ltmp1264, reg, 23
	.short	.Ltmp2704-.Ltmp2703             # Record length
.Ltmp2703:
	.short	4414                            # Record kind: S_LOCAL
	.long	4185                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2704:
	.short	.Ltmp2706-.Ltmp2705             # Record length
.Ltmp2705:
	.short	4414                            # Record kind: S_LOCAL
	.long	4187                            # TypeIndex
	.short	257                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp2706:
	.short	.Ltmp2708-.Ltmp2707             # Record length
.Ltmp2707:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp2708:
	.short	.Ltmp2710-.Ltmp2709             # Record length
.Ltmp2709:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"q"
	.p2align	2, 0x0
.Ltmp2710:
	.cv_def_range	 .Ltmp1263 .Ltmp1267, reg, 24
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2712-.Ltmp2711             # Record length
.Ltmp2711:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4140                            # Inlinee type index
	.cv_inline_linetable	12 1 137 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2712:
	.short	.Ltmp2714-.Ltmp2713             # Record length
.Ltmp2713:
	.short	4414                            # Record kind: S_LOCAL
	.long	4111                            # TypeIndex
	.short	1                               # Flags
	.asciz	"S"
	.p2align	2, 0x0
.Ltmp2714:
	.cv_def_range	 .Ltmp221 .Ltmp226 .Ltmp247 .Ltmp294 .Ltmp357 .Ltmp399 .Ltmp415 .Ltmp419 .Ltmp566 .Ltmp799, reg_rel, 335, 0, 136
	.short	.Ltmp2716-.Ltmp2715             # Record length
.Ltmp2715:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"in"
	.p2align	2, 0x0
.Ltmp2716:
	.cv_def_range	 .Ltmp221 .Ltmp224 .Ltmp247 .Ltmp294 .Ltmp357 .Ltmp364 .Ltmp369 .Ltmp370 .Ltmp415 .Ltmp416 .Ltmp417 .Ltmp419 .Ltmp566 .Ltmp582, reg, 331
	.cv_def_range	 .Ltmp582 .Ltmp799, reg_rel, 335, 0, 184
	.short	.Ltmp2718-.Ltmp2717             # Record length
.Ltmp2717:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"off"
	.p2align	2, 0x0
.Ltmp2718:
	.cv_def_range	 .Ltmp221 .Ltmp226 .Ltmp247 .Ltmp294 .Ltmp357 .Ltmp373 .Ltmp415 .Ltmp419 .Ltmp566 .Ltmp574, reg, 329
	.short	.Ltmp2720-.Ltmp2719             # Record length
.Ltmp2719:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"n"
	.p2align	2, 0x0
.Ltmp2720:
	.cv_def_range	 .Ltmp221 .Ltmp226 .Ltmp247 .Ltmp294 .Ltmp357 .Ltmp399 .Ltmp415 .Ltmp419 .Ltmp566 .Ltmp799, reg_rel, 335, 0, 56
	.short	.Ltmp2722-.Ltmp2721             # Record length
.Ltmp2721:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	0                               # Flags
	.asciz	"X"
	.p2align	2, 0x0
.Ltmp2722:
	.cv_def_range	 .Ltmp222 .Ltmp225, reg, 337
	.cv_def_range	 .Ltmp248 .Ltmp294 .Ltmp357 .Ltmp399 .Ltmp415 .Ltmp419 .Ltmp566 .Ltmp799, frame_ptr_rel, 192
	.short	.Ltmp2724-.Ltmp2723             # Record length
.Ltmp2723:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	256                             # Flags
	.asciz	"kind"
	.p2align	2, 0x0
.Ltmp2724:
	.short	.Ltmp2726-.Ltmp2725             # Record length
.Ltmp2725:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	256                             # Flags
	.asciz	"R"
	.p2align	2, 0x0
.Ltmp2726:
	.short	.Ltmp2728-.Ltmp2727             # Record length
.Ltmp2727:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"i"                             # Name
	.p2align	2, 0x0
.Ltmp2728:
	.short	.Ltmp2730-.Ltmp2729             # Record length
.Ltmp2729:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"r"
	.p2align	2, 0x0
.Ltmp2730:
	.cv_def_range	 .Ltmp259 .Ltmp260 .Ltmp264 .Ltmp285, reg, 362
	.short	.Ltmp2732-.Ltmp2731             # Record length
.Ltmp2731:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"u"
	.p2align	2, 0x0
.Ltmp2732:
	.cv_def_range	 .Ltmp375 .Ltmp378, reg, 18
	.short	.Ltmp2734-.Ltmp2733             # Record length
.Ltmp2733:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4144                            # Inlinee type index
	.cv_inline_linetable	13 2 104 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2734:
	.short	.Ltmp2736-.Ltmp2735             # Record length
.Ltmp2735:
	.short	4414                            # Record kind: S_LOCAL
	.long	4111                            # TypeIndex
	.short	1                               # Flags
	.asciz	"S"
	.p2align	2, 0x0
.Ltmp2736:
	.cv_def_range	 .Ltmp249 .Ltmp254 .Ltmp357 .Ltmp363 .Ltmp417 .Ltmp419 .Ltmp566 .Ltmp799, reg_rel, 335, 0, 136
	.short	.Ltmp2738-.Ltmp2737             # Record length
.Ltmp2737:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"in"
	.p2align	2, 0x0
.Ltmp2738:
	.cv_def_range	 .Ltmp249 .Ltmp254 .Ltmp357 .Ltmp363 .Ltmp417 .Ltmp419 .Ltmp566 .Ltmp582, reg, 331
	.cv_def_range	 .Ltmp582 .Ltmp799, reg_rel, 335, 0, 184
	.short	.Ltmp2740-.Ltmp2739             # Record length
.Ltmp2739:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	257                             # Flags
	.asciz	"R"
	.p2align	2, 0x0
.Ltmp2740:
	.short	.Ltmp2742-.Ltmp2741             # Record length
.Ltmp2741:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"X"
	.p2align	2, 0x0
.Ltmp2742:
	.cv_def_range	 .Ltmp249 .Ltmp254 .Ltmp357 .Ltmp363 .Ltmp417 .Ltmp419 .Ltmp566 .Ltmp799, reg_rel, 335, 0, 192
	.short	.Ltmp2744-.Ltmp2743             # Record length
.Ltmp2743:
	.short	4414                            # Record kind: S_LOCAL
	.long	4141                            # TypeIndex
	.short	1                               # Flags
	.asciz	"T"
	.p2align	2, 0x0
.Ltmp2744:
	.cv_def_range	 .Ltmp575 .Ltmp584, reg, 329
	.cv_def_range	 .Ltmp584 .Ltmp799, reg_rel, 335, 0, 1312
	.short	.Ltmp2746-.Ltmp2745             # Record length
.Ltmp2745:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"n"
	.p2align	2, 0x0
.Ltmp2746:
	.cv_def_range	 .Ltmp249 .Ltmp254 .Ltmp357 .Ltmp363 .Ltmp417 .Ltmp419 .Ltmp566 .Ltmp799, reg_rel, 335, 0, 56
	.short	.Ltmp2748-.Ltmp2747             # Record length
.Ltmp2747:
	.short	4414                            # Record kind: S_LOCAL
	.long	4225                            # TypeIndex
	.short	0                               # Flags
	.asciz	"x"
	.p2align	2, 0x0
.Ltmp2748:
	.cv_def_range	 .Ltmp250 .Ltmp254 .Ltmp357 .Ltmp363 .Ltmp418 .Ltmp419 .Ltmp566 .Ltmp573 .Ltmp576 .Ltmp799, frame_ptr_rel, 1584
	.short	.Ltmp2750-.Ltmp2749             # Record length
.Ltmp2749:
	.short	4414                            # Record kind: S_LOCAL
	.long	4222                            # TypeIndex
	.short	0                               # Flags
	.asciz	"map"
	.p2align	2, 0x0
.Ltmp2750:
	.cv_def_range	 .Ltmp250 .Ltmp254 .Ltmp357 .Ltmp363 .Ltmp418 .Ltmp419 .Ltmp566 .Ltmp573 .Ltmp576 .Ltmp799, frame_ptr_rel, 544
	.short	.Ltmp2752-.Ltmp2751             # Record length
.Ltmp2751:
	.short	4414                            # Record kind: S_LOCAL
	.long	4221                            # TypeIndex
	.short	0                               # Flags
	.asciz	"fq"
	.p2align	2, 0x0
.Ltmp2752:
	.cv_def_range	 .Ltmp591 .Ltmp625, frame_ptr_rel, 1584
	.short	.Ltmp2754-.Ltmp2753             # Record length
.Ltmp2753:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x02, 0x00                      # Value
	.asciz	"o"                             # Name
	.p2align	2, 0x0
.Ltmp2754:
	.short	.Ltmp2756-.Ltmp2755             # Record length
.Ltmp2755:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	256                             # Flags
	.asciz	"mode"
	.p2align	2, 0x0
.Ltmp2756:
	.short	.Ltmp2758-.Ltmp2757             # Record length
.Ltmp2757:
	.short	4414                            # Record kind: S_LOCAL
	.long	4141                            # TypeIndex
	.short	0                               # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp2758:
	.cv_def_range	 .Ltmp577 .Ltmp578, reg, 328
	.cv_def_range	 .Ltmp584 .Ltmp799, frame_ptr_rel, 224
	.short	.Ltmp2760-.Ltmp2759             # Record length
.Ltmp2759:
	.short	4414                            # Record kind: S_LOCAL
	.long	4230                            # TypeIndex
	.short	0                               # Flags
	.asciz	"dt"
	.p2align	2, 0x0
.Ltmp2760:
	.cv_def_range	 .Ltmp249 .Ltmp254 .Ltmp357 .Ltmp363 .Ltmp417 .Ltmp419 .Ltmp566 .Ltmp799, frame_ptr_rel, 144
	.short	.Ltmp2762-.Ltmp2761             # Record length
.Ltmp2761:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"ncls"
	.p2align	2, 0x0
.Ltmp2762:
	.cv_def_range	 .Ltmp358 .Ltmp363 .Ltmp417 .Ltmp419 .Ltmp566 .Ltmp573, reg, 17
	.short	.Ltmp2764-.Ltmp2763             # Record length
.Ltmp2763:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"j"                             # Name
	.p2align	2, 0x0
.Ltmp2764:
	.short	.Ltmp2766-.Ltmp2765             # Record length
.Ltmp2765:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"used"
	.p2align	2, 0x0
.Ltmp2766:
	.short	.Ltmp2768-.Ltmp2767             # Record length
.Ltmp2767:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"u"                             # Name
	.p2align	2, 0x0
.Ltmp2768:
	.short	.Ltmp2770-.Ltmp2769             # Record length
.Ltmp2769:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"s"                             # Name
	.p2align	2, 0x0
.Ltmp2770:
	.short	.Ltmp2772-.Ltmp2771             # Record length
.Ltmp2771:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"cum"                           # Name
	.p2align	2, 0x0
.Ltmp2772:
	.short	.Ltmp2774-.Ltmp2773             # Record length
.Ltmp2773:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"k"
	.p2align	2, 0x0
.Ltmp2774:
	.short	.Ltmp2776-.Ltmp2775             # Record length
.Ltmp2775:
	.short	4414                            # Record kind: S_LOCAL
	.long	4231                            # TypeIndex
	.short	256                             # Flags
	.asciz	"d"
	.p2align	2, 0x0
.Ltmp2776:
	.short	.Ltmp2778-.Ltmp2777             # Record length
.Ltmp2777:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	256                             # Flags
	.asciz	"c"
	.p2align	2, 0x0
.Ltmp2778:
	.short	.Ltmp2780-.Ltmp2779             # Record length
.Ltmp2779:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"q"                             # Name
	.p2align	2, 0x0
.Ltmp2780:
	.short	.Ltmp2782-.Ltmp2781             # Record length
.Ltmp2781:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"len"
	.p2align	2, 0x0
.Ltmp2782:
	.short	.Ltmp2784-.Ltmp2783             # Record length
.Ltmp2783:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	0                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2784:
	.cv_def_range	 .Ltmp628 .Ltmp642 .Ltmp645 .Ltmp670 .Ltmp689 .Ltmp713 .Ltmp762 .Ltmp767, reg, 339
	.cv_def_range	 .Ltmp677 .Ltmp689, reg, 328
	.cv_def_range	 .Ltmp723 .Ltmp734, reg, 336
	.cv_def_range	 .Ltmp744 .Ltmp753, reg, 341
	.short	.Ltmp2786-.Ltmp2785             # Record length
.Ltmp2785:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	0                               # Flags
	.asciz	"raw"
	.p2align	2, 0x0
.Ltmp2786:
	.cv_def_range	 .Ltmp638 .Ltmp645 .Ltmp762 .Ltmp790, reg, 330
	.short	.Ltmp2788-.Ltmp2787             # Record length
.Ltmp2787:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"x0"
	.p2align	2, 0x0
.Ltmp2788:
	.cv_def_range	 .Ltmp629 .Ltmp636 .Ltmp669 .Ltmp670 .Ltmp674 .Ltmp707, reg, 366
	.short	.Ltmp2790-.Ltmp2789             # Record length
.Ltmp2789:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"x1"
	.p2align	2, 0x0
.Ltmp2790:
	.cv_def_range	 .Ltmp630 .Ltmp670 .Ltmp675 .Ltmp728 .Ltmp762 .Ltmp799, reg, 364
	.short	.Ltmp2792-.Ltmp2791             # Record length
.Ltmp2791:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"x2"
	.p2align	2, 0x0
.Ltmp2792:
	.cv_def_range	 .Ltmp631 .Ltmp637 .Ltmp669 .Ltmp670 .Ltmp676 .Ltmp749, reg, 362
	.short	.Ltmp2794-.Ltmp2793             # Record length
.Ltmp2793:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"x3"
	.p2align	2, 0x0
.Ltmp2794:
	.cv_def_range	 .Ltmp632 .Ltmp637 .Ltmp669 .Ltmp682 .Ltmp692 .Ltmp762, reg, 18
	.short	.Ltmp2796-.Ltmp2795             # Record length
.Ltmp2795:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"i"                             # Name
	.p2align	2, 0x0
.Ltmp2796:
	.short	.Ltmp2798-.Ltmp2797             # Record length
.Ltmp2797:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"bp"                            # Name
	.p2align	2, 0x0
.Ltmp2798:
	.short	.Ltmp2800-.Ltmp2799             # Record length
.Ltmp2799:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"r"
	.p2align	2, 0x0
.Ltmp2800:
	.cv_def_range	 .Ltmp768 .Ltmp779, reg, 360
	.short	.Ltmp2802-.Ltmp2801             # Record length
.Ltmp2801:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"L"
	.p2align	2, 0x0
.Ltmp2802:
	.short	.Ltmp2804-.Ltmp2803             # Record length
.Ltmp2803:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"nz"
	.p2align	2, 0x0
.Ltmp2804:
	.short	.Ltmp2806-.Ltmp2805             # Record length
.Ltmp2805:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"ln"
	.p2align	2, 0x0
.Ltmp2806:
	.short	.Ltmp2808-.Ltmp2807             # Record length
.Ltmp2807:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	256                             # Flags
	.asciz	"w"
	.p2align	2, 0x0
.Ltmp2808:
	.short	.Ltmp2810-.Ltmp2809             # Record length
.Ltmp2809:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	0                               # Flags
	.asciz	"z"
	.p2align	2, 0x0
.Ltmp2810:
	.cv_def_range	 .Ltmp773 .Ltmp775, reg, 339
	.short	.Ltmp2812-.Ltmp2811             # Record length
.Ltmp2811:
	.short	4414                            # Record kind: S_LOCAL
	.long	19                              # TypeIndex
	.short	256                             # Flags
	.asciz	"d"
	.p2align	2, 0x0
.Ltmp2812:
	.short	.Ltmp2814-.Ltmp2813             # Record length
.Ltmp2813:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp2814:
	.cv_def_range	 .Ltmp792 .Ltmp794, reg, 19
	.short	.Ltmp2816-.Ltmp2815             # Record length
.Ltmp2815:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2816:
	.short	.Ltmp2818-.Ltmp2817             # Record length
.Ltmp2817:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4155                            # Inlinee type index
	.cv_inline_linetable	27 2 24 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2818:
	.short	.Ltmp2820-.Ltmp2819             # Record length
.Ltmp2819:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2820:
	.short	.Ltmp2822-.Ltmp2821             # Record length
.Ltmp2821:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp2822:
	.cv_def_range	 .Ltmp645 .Ltmp648, reg, 333
	.short	.Ltmp2824-.Ltmp2823             # Record length
.Ltmp2823:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2824:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2826-.Ltmp2825             # Record length
.Ltmp2825:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4169                            # Inlinee type index
	.cv_inline_linetable	28 1 77 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2826:
	.short	.Ltmp2828-.Ltmp2827             # Record length
.Ltmp2827:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2828:
	.cv_def_range	 .Ltmp655 .Ltmp655 .Ltmp660 .Ltmp663, reg, 19
	.short	.Ltmp2830-.Ltmp2829             # Record length
.Ltmp2829:
	.short	4414                            # Record kind: S_LOCAL
	.long	4164                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2830:
	.short	.Ltmp2832-.Ltmp2831             # Record length
.Ltmp2831:
	.short	4414                            # Record kind: S_LOCAL
	.long	4166                            # TypeIndex
	.short	1                               # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp2832:
	.cv_def_range	 .Ltmp649 .Ltmp652, reg, 337
	.short	.Ltmp2834-.Ltmp2833             # Record length
.Ltmp2833:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	257                             # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp2834:
	.short	.Ltmp2836-.Ltmp2835             # Record length
.Ltmp2835:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp2836:
	.cv_def_range	 .Ltmp650 .Ltmp654, reg, 19
	.short	.Ltmp2838-.Ltmp2837             # Record length
.Ltmp2837:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp2838:
	.short	.Ltmp2840-.Ltmp2839             # Record length
.Ltmp2839:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"fc"
	.p2align	2, 0x0
.Ltmp2840:
	.cv_def_range	 .Ltmp652 .Ltmp653, reg, 361
	.short	.Ltmp2842-.Ltmp2841             # Record length
.Ltmp2841:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"w"
	.p2align	2, 0x0
.Ltmp2842:
	.short	.Ltmp2844-.Ltmp2843             # Record length
.Ltmp2843:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp2844:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2846-.Ltmp2845             # Record length
.Ltmp2845:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4155                            # Inlinee type index
	.cv_inline_linetable	29 2 24 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2846:
	.short	.Ltmp2848-.Ltmp2847             # Record length
.Ltmp2847:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2848:
	.short	.Ltmp2850-.Ltmp2849             # Record length
.Ltmp2849:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	257                             # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp2850:
	.short	.Ltmp2852-.Ltmp2851             # Record length
.Ltmp2851:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2852:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2854-.Ltmp2853             # Record length
.Ltmp2853:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4169                            # Inlinee type index
	.cv_inline_linetable	30 1 77 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2854:
	.short	.Ltmp2856-.Ltmp2855             # Record length
.Ltmp2855:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2856:
	.cv_def_range	 .Ltmp678 .Ltmp682 .Ltmp691 .Ltmp694, reg, 18
	.cv_def_range	 .Ltmp685 .Ltmp688, reg, 19
	.short	.Ltmp2858-.Ltmp2857             # Record length
.Ltmp2857:
	.short	4414                            # Record kind: S_LOCAL
	.long	4164                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2858:
	.short	.Ltmp2860-.Ltmp2859             # Record length
.Ltmp2859:
	.short	4414                            # Record kind: S_LOCAL
	.long	4166                            # TypeIndex
	.short	1                               # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp2860:
	.cv_def_range	 .Ltmp678 .Ltmp681, reg, 339
	.short	.Ltmp2862-.Ltmp2861             # Record length
.Ltmp2861:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	257                             # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp2862:
	.short	.Ltmp2864-.Ltmp2863             # Record length
.Ltmp2863:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp2864:
	.cv_def_range	 .Ltmp679 .Ltmp684, reg, 19
	.short	.Ltmp2866-.Ltmp2865             # Record length
.Ltmp2865:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp2866:
	.short	.Ltmp2868-.Ltmp2867             # Record length
.Ltmp2867:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"fc"
	.p2align	2, 0x0
.Ltmp2868:
	.cv_def_range	 .Ltmp681 .Ltmp683, reg, 363
	.short	.Ltmp2870-.Ltmp2869             # Record length
.Ltmp2869:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"w"
	.p2align	2, 0x0
.Ltmp2870:
	.short	.Ltmp2872-.Ltmp2871             # Record length
.Ltmp2871:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp2872:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2874-.Ltmp2873             # Record length
.Ltmp2873:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4155                            # Inlinee type index
	.cv_inline_linetable	31 2 24 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2874:
	.short	.Ltmp2876-.Ltmp2875             # Record length
.Ltmp2875:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2876:
	.short	.Ltmp2878-.Ltmp2877             # Record length
.Ltmp2877:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp2878:
	.cv_def_range	 .Ltmp698 .Ltmp701, reg, 337
	.short	.Ltmp2880-.Ltmp2879             # Record length
.Ltmp2879:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2880:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2882-.Ltmp2881             # Record length
.Ltmp2881:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4169                            # Inlinee type index
	.cv_inline_linetable	32 1 77 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2882:
	.short	.Ltmp2884-.Ltmp2883             # Record length
.Ltmp2883:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2884:
	.cv_def_range	 .Ltmp703 .Ltmp707, reg, 366
	.cv_def_range	 .Ltmp710 .Ltmp713, reg, 24
	.short	.Ltmp2886-.Ltmp2885             # Record length
.Ltmp2885:
	.short	4414                            # Record kind: S_LOCAL
	.long	4164                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2886:
	.short	.Ltmp2888-.Ltmp2887             # Record length
.Ltmp2887:
	.short	4414                            # Record kind: S_LOCAL
	.long	4166                            # TypeIndex
	.short	1                               # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp2888:
	.cv_def_range	 .Ltmp703 .Ltmp706, reg, 328
	.short	.Ltmp2890-.Ltmp2889             # Record length
.Ltmp2889:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	257                             # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp2890:
	.short	.Ltmp2892-.Ltmp2891             # Record length
.Ltmp2891:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp2892:
	.cv_def_range	 .Ltmp704 .Ltmp709, reg, 24
	.short	.Ltmp2894-.Ltmp2893             # Record length
.Ltmp2893:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp2894:
	.short	.Ltmp2896-.Ltmp2895             # Record length
.Ltmp2895:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"fc"
	.p2align	2, 0x0
.Ltmp2896:
	.cv_def_range	 .Ltmp706 .Ltmp708, reg, 17
	.short	.Ltmp2898-.Ltmp2897             # Record length
.Ltmp2897:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"w"
	.p2align	2, 0x0
.Ltmp2898:
	.short	.Ltmp2900-.Ltmp2899             # Record length
.Ltmp2899:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp2900:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2902-.Ltmp2901             # Record length
.Ltmp2901:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4155                            # Inlinee type index
	.cv_inline_linetable	33 2 24 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2902:
	.short	.Ltmp2904-.Ltmp2903             # Record length
.Ltmp2903:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2904:
	.short	.Ltmp2906-.Ltmp2905             # Record length
.Ltmp2905:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	257                             # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp2906:
	.short	.Ltmp2908-.Ltmp2907             # Record length
.Ltmp2907:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2908:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2910-.Ltmp2909             # Record length
.Ltmp2909:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4169                            # Inlinee type index
	.cv_inline_linetable	34 1 77 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2910:
	.short	.Ltmp2912-.Ltmp2911             # Record length
.Ltmp2911:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2912:
	.cv_def_range	 .Ltmp724 .Ltmp728, reg, 364
	.cv_def_range	 .Ltmp731 .Ltmp734, reg, 363
	.short	.Ltmp2914-.Ltmp2913             # Record length
.Ltmp2913:
	.short	4414                            # Record kind: S_LOCAL
	.long	4164                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2914:
	.short	.Ltmp2916-.Ltmp2915             # Record length
.Ltmp2915:
	.short	4414                            # Record kind: S_LOCAL
	.long	4166                            # TypeIndex
	.short	1                               # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp2916:
	.cv_def_range	 .Ltmp724 .Ltmp727, reg, 328
	.short	.Ltmp2918-.Ltmp2917             # Record length
.Ltmp2917:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	257                             # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp2918:
	.short	.Ltmp2920-.Ltmp2919             # Record length
.Ltmp2919:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp2920:
	.cv_def_range	 .Ltmp725 .Ltmp730, reg, 363
	.short	.Ltmp2922-.Ltmp2921             # Record length
.Ltmp2921:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp2922:
	.short	.Ltmp2924-.Ltmp2923             # Record length
.Ltmp2923:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"fc"
	.p2align	2, 0x0
.Ltmp2924:
	.cv_def_range	 .Ltmp727 .Ltmp729, reg, 17
	.short	.Ltmp2926-.Ltmp2925             # Record length
.Ltmp2925:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"w"
	.p2align	2, 0x0
.Ltmp2926:
	.short	.Ltmp2928-.Ltmp2927             # Record length
.Ltmp2927:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp2928:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2930-.Ltmp2929             # Record length
.Ltmp2929:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4155                            # Inlinee type index
	.cv_inline_linetable	35 2 24 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2930:
	.short	.Ltmp2932-.Ltmp2931             # Record length
.Ltmp2931:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2932:
	.short	.Ltmp2934-.Ltmp2933             # Record length
.Ltmp2933:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	257                             # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp2934:
	.short	.Ltmp2936-.Ltmp2935             # Record length
.Ltmp2935:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2936:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2938-.Ltmp2937             # Record length
.Ltmp2937:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4169                            # Inlinee type index
	.cv_inline_linetable	36 1 77 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2938:
	.short	.Ltmp2940-.Ltmp2939             # Record length
.Ltmp2939:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2940:
	.cv_def_range	 .Ltmp745 .Ltmp749, reg, 362
	.cv_def_range	 .Ltmp752 .Ltmp755, reg, 20
	.short	.Ltmp2942-.Ltmp2941             # Record length
.Ltmp2941:
	.short	4414                            # Record kind: S_LOCAL
	.long	4164                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2942:
	.short	.Ltmp2944-.Ltmp2943             # Record length
.Ltmp2943:
	.short	4414                            # Record kind: S_LOCAL
	.long	4166                            # TypeIndex
	.short	1                               # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp2944:
	.cv_def_range	 .Ltmp745 .Ltmp748, reg, 331
	.short	.Ltmp2946-.Ltmp2945             # Record length
.Ltmp2945:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	257                             # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp2946:
	.short	.Ltmp2948-.Ltmp2947             # Record length
.Ltmp2947:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp2948:
	.cv_def_range	 .Ltmp746 .Ltmp751, reg, 20
	.short	.Ltmp2950-.Ltmp2949             # Record length
.Ltmp2949:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp2950:
	.short	.Ltmp2952-.Ltmp2951             # Record length
.Ltmp2951:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"fc"
	.p2align	2, 0x0
.Ltmp2952:
	.cv_def_range	 .Ltmp748 .Ltmp750, reg, 19
	.short	.Ltmp2954-.Ltmp2953             # Record length
.Ltmp2953:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"w"
	.p2align	2, 0x0
.Ltmp2954:
	.short	.Ltmp2956-.Ltmp2955             # Record length
.Ltmp2955:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp2956:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2958-.Ltmp2957             # Record length
.Ltmp2957:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4155                            # Inlinee type index
	.cv_inline_linetable	37 2 24 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2958:
	.short	.Ltmp2960-.Ltmp2959             # Record length
.Ltmp2959:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2960:
	.short	.Ltmp2962-.Ltmp2961             # Record length
.Ltmp2961:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp2962:
	.cv_def_range	 .Ltmp767 .Ltmp782, reg, 328
	.short	.Ltmp2964-.Ltmp2963             # Record length
.Ltmp2963:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2964:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2966-.Ltmp2965             # Record length
.Ltmp2965:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4158                            # Inlinee type index
	.cv_inline_linetable	38 2 27 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2966:
	.short	.Ltmp2968-.Ltmp2967             # Record length
.Ltmp2967:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"u"
	.p2align	2, 0x0
.Ltmp2968:
	.cv_def_range	 .Ltmp776 .Ltmp779, reg, 360
	.short	.Ltmp2970-.Ltmp2969             # Record length
.Ltmp2969:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp2970:
	.cv_def_range	 .Ltmp776 .Ltmp779, reg, 360
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2972-.Ltmp2971             # Record length
.Ltmp2971:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4172                            # Inlinee type index
	.cv_inline_linetable	39 2 28 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2972:
	.short	.Ltmp2974-.Ltmp2973             # Record length
.Ltmp2973:
	.short	4414                            # Record kind: S_LOCAL
	.long	19                              # TypeIndex
	.short	257                             # Flags
	.asciz	"o"
	.p2align	2, 0x0
.Ltmp2974:
	.short	.Ltmp2976-.Ltmp2975             # Record length
.Ltmp2975:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp2976:
	.cv_def_range	 .Ltmp778 .Ltmp783, reg, 362
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2978-.Ltmp2977             # Record length
.Ltmp2977:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4175                            # Inlinee type index
	.cv_inline_linetable	40 2 25 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2978:
	.short	.Ltmp2980-.Ltmp2979             # Record length
.Ltmp2979:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2980:
	.cv_def_range	 .Ltmp780 .Ltmp783, reg_rel, 335, 0, 1312
	.short	.Ltmp2982-.Ltmp2981             # Record length
.Ltmp2981:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp2982:
	.cv_def_range	 .Ltmp780 .Ltmp782, reg, 328
	.short	.Ltmp2984-.Ltmp2983             # Record length
.Ltmp2983:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"x"
	.p2align	2, 0x0
.Ltmp2984:
	.cv_def_range	 .Ltmp780 .Ltmp783, reg, 360
	.short	.Ltmp2986-.Ltmp2985             # Record length
.Ltmp2985:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2986:
	.cv_def_range	 .Ltmp780 .Ltmp783, reg, 360
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2988-.Ltmp2987             # Record length
.Ltmp2987:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4175                            # Inlinee type index
	.cv_inline_linetable	41 2 25 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2988:
	.short	.Ltmp2990-.Ltmp2989             # Record length
.Ltmp2989:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp2990:
	.cv_def_range	 .Ltmp796 .Ltmp799, reg_rel, 335, 0, 1312
	.short	.Ltmp2992-.Ltmp2991             # Record length
.Ltmp2991:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp2992:
	.cv_def_range	 .Ltmp796 .Ltmp798, reg, 328
	.short	.Ltmp2994-.Ltmp2993             # Record length
.Ltmp2993:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"x"
	.p2align	2, 0x0
.Ltmp2994:
	.cv_def_range	 .Ltmp796 .Ltmp799, reg, 360
	.short	.Ltmp2996-.Ltmp2995             # Record length
.Ltmp2995:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp2996:
	.cv_def_range	 .Ltmp796 .Ltmp799, reg, 360
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp2998-.Ltmp2997             # Record length
.Ltmp2997:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4147                            # Inlinee type index
	.cv_inline_linetable	14 1 106 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp2998:
	.short	.Ltmp3000-.Ltmp2999             # Record length
.Ltmp2999:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"u"
	.p2align	2, 0x0
.Ltmp3000:
	.cv_def_range	 .Ltmp266 .Ltmp285, reg, 362
	.short	.Ltmp3002-.Ltmp3001             # Record length
.Ltmp3001:
	.short	4414                            # Record kind: S_LOCAL
	.long	1569                            # TypeIndex
	.short	257                             # Flags
	.asciz	"h"
	.p2align	2, 0x0
.Ltmp3002:
	.short	.Ltmp3004-.Ltmp3003             # Record length
.Ltmp3003:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp3004:
	.cv_def_range	 .Ltmp267 .Ltmp273 .Ltmp274 .Ltmp276 .Ltmp278 .Ltmp281 .Ltmp284 .Ltmp291, reg, 366
	.short	.Ltmp3006-.Ltmp3005             # Record length
.Ltmp3005:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp3006:
	.short	.Ltmp3008-.Ltmp3007             # Record length
.Ltmp3007:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp3008:
	.cv_def_range	 .Ltmp269 .Ltmp277 .Ltmp278 .Ltmp283 .Ltmp284 .Ltmp288, reg, 361
	.short	.Ltmp3010-.Ltmp3009             # Record length
.Ltmp3009:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"sh"
	.p2align	2, 0x0
.Ltmp3010:
	.cv_def_range	 .Ltmp287 .Ltmp293, reg, 362
	.short	.Ltmp3012-.Ltmp3011             # Record length
.Ltmp3011:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3012:
	.cv_def_range	 .Ltmp288 .Ltmp292, reg, 361
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3014-.Ltmp3013             # Record length
.Ltmp3013:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4150                            # Inlinee type index
	.cv_inline_linetable	17 1 115 .Lfunc_begin2 .Lfunc_end2
	.p2align	2, 0x0
.Ltmp3014:
	.short	.Ltmp3016-.Ltmp3015             # Record length
.Ltmp3015:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	257                             # Flags
	.asciz	"h"
	.p2align	2, 0x0
.Ltmp3016:
	.short	.Ltmp3018-.Ltmp3017             # Record length
.Ltmp3017:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp3018:
	.cv_def_range	 .Ltmp380 .Ltmp388 .Ltmp389 .Ltmp390 .Ltmp392 .Ltmp393 .Ltmp396 .Ltmp397, reg, 19
	.short	.Ltmp3020-.Ltmp3019             # Record length
.Ltmp3019:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp3020:
	.cv_def_range	 .Ltmp381 .Ltmp386 .Ltmp389 .Ltmp394 .Ltmp396 .Ltmp399, reg, 360
	.short	.Ltmp3022-.Ltmp3021             # Record length
.Ltmp3021:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp3022:
	.short	.Ltmp3024-.Ltmp3023             # Record length
.Ltmp3023:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"k"                             # Name
	.p2align	2, 0x0
.Ltmp3024:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	2                               # Record length
	.short	4431                            # Record kind: S_PROC_ID_END
.Ltmp2364:
	.p2align	2, 0x0
	.cv_linetable	9, wthread, .Lfunc_end2
	.long	241                             # Symbol subsection for enc_block16
	.long	.Ltmp3026-.Ltmp3025             # Subsection size
.Ltmp3025:
	.short	.Ltmp3028-.Ltmp3027             # Record length
.Ltmp3027:
	.short	4422                            # Record kind: S_LPROC32_ID
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	0                               # PtrNext
	.long	.Lfunc_end3-enc_block16         # Code size
	.long	0                               # Offset after prologue
	.long	0                               # Offset before epilogue
	.long	4232                            # Function type index
	.secrel32	enc_block16             # Function section relative address
	.secidx	enc_block16                     # Function section index
	.byte	129                             # Flags
	.asciz	"enc_block16"                   # Function name
	.p2align	2, 0x0
.Ltmp3028:
	.short	.Ltmp3030-.Ltmp3029             # Record length
.Ltmp3029:
	.short	4114                            # Record kind: S_FRAMEPROC
	.long	3104                            # FrameSize
	.long	0                               # Padding
	.long	0                               # Offset of padding
	.long	56                              # Bytes of callee saved registers
	.long	0                               # Exception handler offset
	.short	0                               # Exception handler section
	.long	1204224                         # Flags (defines frame register)
	.p2align	2, 0x0
.Ltmp3030:
	.short	.Ltmp3032-.Ltmp3031             # Record length
.Ltmp3031:
	.short	4456                            # Record kind: S_INLINEES
	.long	6                               # Count
	.long	4163                            # Inlinee
	.long	4178                            # Inlinee
	.long	4183                            # Inlinee
	.long	4190                            # Inlinee
	.long	4191                            # Inlinee
	.long	4192                            # Inlinee
	.p2align	2, 0x0
.Ltmp3032:
	.short	.Ltmp3034-.Ltmp3033             # Record length
.Ltmp3033:
	.short	4414                            # Record kind: S_LOCAL
	.long	4111                            # TypeIndex
	.short	1                               # Flags
	.asciz	"S"
	.p2align	2, 0x0
.Ltmp3034:
	.cv_def_range	 .Lfunc_begin3 .Ltmp1295, reg, 330
	.cv_def_range	 .Ltmp1295 .Ltmp1910 .Ltmp1912 .Lfunc_end3, reg_rel, 335, 0, 56
	.short	.Ltmp3036-.Ltmp3035             # Record length
.Ltmp3035:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"T"
	.p2align	2, 0x0
.Ltmp3036:
	.cv_def_range	 .Lfunc_begin3 .Ltmp1298, reg, 331
	.cv_def_range	 .Ltmp1298 .Ltmp1303 .Ltmp1389 .Ltmp1413, reg, 340
	.cv_def_range	 .Ltmp1303 .Ltmp1389 .Ltmp1413 .Ltmp1478 .Ltmp1912 .Lfunc_end3, reg_rel, 335, 0, 72
	.short	.Ltmp3038-.Ltmp3037             # Record length
.Ltmp3037:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"R"
	.p2align	2, 0x0
.Ltmp3038:
	.cv_def_range	 .Lfunc_begin3 .Ltmp1300, reg, 336
	.cv_def_range	 .Ltmp1300 .Ltmp1315 .Ltmp1319 .Ltmp1327 .Ltmp1342 .Ltmp1345, reg, 329
	.cv_def_range	 .Ltmp1315 .Ltmp1319 .Ltmp1327 .Ltmp1342, reg, 342
	.short	.Ltmp3040-.Ltmp3039             # Record length
.Ltmp3039:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"X"
	.p2align	2, 0x0
.Ltmp3040:
	.cv_def_range	 .Lfunc_begin3 .Ltmp1298, reg, 337
	.cv_def_range	 .Ltmp1298 .Ltmp1302 .Ltmp1389 .Ltmp1413, reg, 343
	.cv_def_range	 .Ltmp1302 .Ltmp1389 .Ltmp1413 .Ltmp1478 .Ltmp1912 .Lfunc_end3, reg_rel, 335, 0, 352
	.short	.Ltmp3042-.Ltmp3041             # Record length
.Ltmp3041:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"n"
	.p2align	2, 0x0
.Ltmp3042:
	.cv_def_range	 .Ltmp1289 .Lfunc_end3, frame_ptr_rel, 3072
	.short	.Ltmp3044-.Ltmp3043             # Record length
.Ltmp3043:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	1                               # Flags
	.asciz	"out"
	.p2align	2, 0x0
.Ltmp3044:
	.cv_def_range	 .Ltmp1289 .Lfunc_end3, frame_ptr_rel, 3080
	.short	.Ltmp3046-.Ltmp3045             # Record length
.Ltmp3045:
	.short	4414                            # Record kind: S_LOCAL
	.long	4221                            # TypeIndex
	.short	0                               # Flags
	.asciz	"f"
	.p2align	2, 0x0
.Ltmp3046:
	.cv_def_range	 .Ltmp1290 .Ltmp1916, frame_ptr_rel, 880
	.short	.Ltmp3048-.Ltmp3047             # Record length
.Ltmp3047:
	.short	4414                            # Record kind: S_LOCAL
	.long	4222                            # TypeIndex
	.short	0                               # Flags
	.asciz	"map"
	.p2align	2, 0x0
.Ltmp3048:
	.cv_def_range	 .Ltmp1290 .Ltmp1916, frame_ptr_rel, 416
	.short	.Ltmp3050-.Ltmp3049             # Record length
.Ltmp3049:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"o"                             # Name
	.p2align	2, 0x0
.Ltmp3050:
	.short	.Ltmp3052-.Ltmp3051             # Record length
.Ltmp3051:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"rawlen"                        # Name
	.p2align	2, 0x0
.Ltmp3052:
	.short	.Ltmp3054-.Ltmp3053             # Record length
.Ltmp3053:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x01, 0x00                      # Value
	.asciz	"mode"                          # Name
	.p2align	2, 0x0
.Ltmp3054:
	.short	.Ltmp3056-.Ltmp3055             # Record length
.Ltmp3055:
	.short	4414                            # Record kind: S_LOCAL
	.long	4141                            # TypeIndex
	.short	0                               # Flags
	.asciz	"raw"
	.p2align	2, 0x0
.Ltmp3056:
	.cv_def_range	 .Ltmp1291 .Ltmp1297, reg, 333
	.cv_def_range	 .Ltmp1297 .Ltmp1910 .Ltmp1912 .Lfunc_end3, frame_ptr_rel, 96
	.short	.Ltmp3058-.Ltmp3057             # Record length
.Ltmp3057:
	.short	4414                            # Record kind: S_LOCAL
	.long	4141                            # TypeIndex
	.short	0                               # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp3058:
	.cv_def_range	 .Ltmp1292 .Ltmp1293, reg, 328
	.cv_def_range	 .Ltmp1293 .Ltmp1910 .Ltmp1912 .Lfunc_end3, frame_ptr_rel, 48
	.short	.Ltmp3060-.Ltmp3059             # Record length
.Ltmp3059:
	.short	4414                            # Record kind: S_LOCAL
	.long	4141                            # TypeIndex
	.short	0                               # Flags
	.asciz	"cx"
	.p2align	2, 0x0
.Ltmp3060:
	.cv_def_range	 .Ltmp1294 .Ltmp1296, reg, 341
	.cv_def_range	 .Ltmp1296 .Ltmp1910 .Ltmp1912 .Lfunc_end3, frame_ptr_rel, 152
	.short	.Ltmp3062-.Ltmp3061             # Record length
.Ltmp3061:
	.short	4359                            # Record kind: S_CONSTANT
	.long	33                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"used"                          # Name
	.p2align	2, 0x0
.Ltmp3062:
	.short	.Ltmp3064-.Ltmp3063             # Record length
.Ltmp3063:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"i"                             # Name
	.p2align	2, 0x0
.Ltmp3064:
	.short	.Ltmp3066-.Ltmp3065             # Record length
.Ltmp3065:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"c"                             # Name
	.p2align	2, 0x0
.Ltmp3066:
	.short	.Ltmp3068-.Ltmp3067             # Record length
.Ltmp3067:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"s"                             # Name
	.p2align	2, 0x0
.Ltmp3068:
	.short	.Ltmp3070-.Ltmp3069             # Record length
.Ltmp3069:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x40, 0x00                      # Value
	.asciz	"l"                             # Name
	.p2align	2, 0x0
.Ltmp3070:
	.short	.Ltmp3072-.Ltmp3071             # Record length
.Ltmp3071:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x40, 0x00                      # Value
	.asciz	"nctx"                          # Name
	.p2align	2, 0x0
.Ltmp3072:
	.short	.Ltmp3074-.Ltmp3073             # Record length
.Ltmp3073:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x01, 0x00                      # Value
	.asciz	"up"                            # Name
	.p2align	2, 0x0
.Ltmp3074:
	.short	.Ltmp3076-.Ltmp3075             # Record length
.Ltmp3075:
	.short	4414                            # Record kind: S_LOCAL
	.long	4223                            # TypeIndex
	.short	0                               # Flags
	.asciz	"tot"
	.p2align	2, 0x0
.Ltmp3076:
	.cv_def_range	 .Ltmp1413 .Ltmp1472 .Ltmp1915 .Ltmp1916, frame_ptr_rel, 880
	.short	.Ltmp3078-.Ltmp3077             # Record length
.Ltmp3077:
	.short	4414                            # Record kind: S_LOCAL
	.long	4224                            # TypeIndex
	.short	0                               # Flags
	.asciz	"own"
	.p2align	2, 0x0
.Ltmp3078:
	.cv_def_range	 .Ltmp1413 .Ltmp1472 .Ltmp1915 .Ltmp1916, frame_ptr_rel, 160
	.short	.Ltmp3080-.Ltmp3079             # Record length
.Ltmp3079:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"k"
	.p2align	2, 0x0
.Ltmp3080:
	.cv_def_range	 .Ltmp1425 .Ltmp1442 .Ltmp1443 .Ltmp1446, reg, 332
	.short	.Ltmp3082-.Ltmp3081             # Record length
.Ltmp3081:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x1f, 0x00                      # Value
	.asciz	"ncls"                          # Name
	.p2align	2, 0x0
.Ltmp3082:
	.short	.Ltmp3084-.Ltmp3083             # Record length
.Ltmp3083:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"j"                             # Name
	.p2align	2, 0x0
.Ltmp3084:
	.short	.Ltmp3086-.Ltmp3085             # Record length
.Ltmp3085:
	.short	4359                            # Record kind: S_CONSTANT
	.long	33                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"k"                             # Name
	.p2align	2, 0x0
.Ltmp3086:
	.short	.Ltmp3088-.Ltmp3087             # Record length
.Ltmp3087:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	256                             # Flags
	.asciz	"kp"
	.p2align	2, 0x0
.Ltmp3088:
	.short	.Ltmp3090-.Ltmp3089             # Record length
.Ltmp3089:
	.short	4414                            # Record kind: S_LOCAL
	.long	4225                            # TypeIndex
	.short	0                               # Flags
	.asciz	"x"
	.p2align	2, 0x0
.Ltmp3090:
	.cv_def_range	 .Ltmp1804 .Ltmp1851, reg_rel, 335, 193, 172
	.cv_def_range	 .Ltmp1897 .Ltmp1899, reg_rel, 335, 1, 160
	.cv_def_range	 .Ltmp1899 .Ltmp1910, frame_ptr_rel, 160
	.short	.Ltmp3092-.Ltmp3091             # Record length
.Ltmp3091:
	.short	4414                            # Record kind: S_LOCAL
	.long	4184                            # TypeIndex
	.short	0                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3092:
	.cv_def_range	 .Ltmp1798 .Ltmp1807 .Ltmp1814 .Ltmp1823 .Ltmp1830 .Ltmp1834 .Ltmp1840 .Ltmp1906, reg, 331
	.short	.Ltmp3094-.Ltmp3093             # Record length
.Ltmp3093:
	.short	4359                            # Record kind: S_CONSTANT
	.long	117                             # Type
	.byte	0x03, 0x80, 0x00, 0x80          # Value
	.byte	0x00, 0x00
	.asciz	"x0"                            # Name
	.p2align	2, 0x0
.Ltmp3094:
	.short	.Ltmp3096-.Ltmp3095             # Record length
.Ltmp3095:
	.short	4359                            # Record kind: S_CONSTANT
	.long	117                             # Type
	.byte	0x03, 0x80, 0x00, 0x80          # Value
	.byte	0x00, 0x00
	.asciz	"x1"                            # Name
	.p2align	2, 0x0
.Ltmp3096:
	.short	.Ltmp3098-.Ltmp3097             # Record length
.Ltmp3097:
	.short	4359                            # Record kind: S_CONSTANT
	.long	117                             # Type
	.byte	0x03, 0x80, 0x00, 0x80          # Value
	.byte	0x00, 0x00
	.asciz	"x2"                            # Name
	.p2align	2, 0x0
.Ltmp3098:
	.short	.Ltmp3100-.Ltmp3099             # Record length
.Ltmp3099:
	.short	4359                            # Record kind: S_CONSTANT
	.long	117                             # Type
	.byte	0x03, 0x80, 0x00, 0x80          # Value
	.byte	0x00, 0x00
	.asciz	"x3"                            # Name
	.p2align	2, 0x0
.Ltmp3100:
	.short	.Ltmp3102-.Ltmp3101             # Record length
.Ltmp3101:
	.short	4414                            # Record kind: S_LOCAL
	.long	4228                            # TypeIndex
	.short	0                               # Flags
	.asciz	"en"
	.p2align	2, 0x0
.Ltmp3102:
	.cv_def_range	 .Ltmp1799 .Ltmp1902, reg, 328
	.short	.Ltmp3104-.Ltmp3103             # Record length
.Ltmp3103:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"len"
	.p2align	2, 0x0
.Ltmp3104:
	.cv_def_range	 .Ltmp1903 .Ltmp1906, reg, 17
	.cv_def_range	 .Ltmp1906 .Ltmp1907, reg, 24
	.short	.Ltmp3106-.Ltmp3105             # Record length
.Ltmp3105:
	.short	4355                            # Record kind: S_BLOCK32
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	.Ltmp1388-.Ltmp1299             # Code size
	.secrel32	.Ltmp1299               # Function section relative address
	.secidx	.Lfunc_begin3                   # Function section index
	.byte	0                               # Lexical block name
	.p2align	2, 0x0
.Ltmp3106:
	.short	.Ltmp3108-.Ltmp3107             # Record length
.Ltmp3107:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"acc"                           # Name
	.p2align	2, 0x0
.Ltmp3108:
	.short	.Ltmp3110-.Ltmp3109             # Record length
.Ltmp3109:
	.short	4359                            # Record kind: S_CONSTANT
	.long	117                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"nb"                            # Name
	.p2align	2, 0x0
.Ltmp3110:
	.short	.Ltmp3112-.Ltmp3111             # Record length
.Ltmp3111:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"pos"                           # Name
	.p2align	2, 0x0
.Ltmp3112:
	.short	.Ltmp3114-.Ltmp3113             # Record length
.Ltmp3113:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"cd"                            # Name
	.p2align	2, 0x0
.Ltmp3114:
	.short	.Ltmp3116-.Ltmp3115             # Record length
.Ltmp3115:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"cs"                            # Name
	.p2align	2, 0x0
.Ltmp3116:
	.short	.Ltmp3118-.Ltmp3117             # Record length
.Ltmp3117:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	256                             # Flags
	.asciz	"nsc"
	.p2align	2, 0x0
.Ltmp3118:
	.short	.Ltmp3120-.Ltmp3119             # Record length
.Ltmp3119:
	.short	4414                            # Record kind: S_LOCAL
	.long	4226                            # TypeIndex
	.short	0                               # Flags
	.asciz	"hd"
	.p2align	2, 0x0
.Ltmp3120:
	.cv_def_range	 .Ltmp1299 .Ltmp1389, frame_ptr_rel, 56
	.short	.Ltmp3122-.Ltmp3121             # Record length
.Ltmp3121:
	.short	4355                            # Record kind: S_BLOCK32
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	.Ltmp1325-.Ltmp1305             # Code size
	.secrel32	.Ltmp1305               # Function section relative address
	.secidx	.Lfunc_begin3                   # Function section index
	.byte	0                               # Lexical block name
	.p2align	2, 0x0
.Ltmp3122:
	.short	.Ltmp3124-.Ltmp3123             # Record length
.Ltmp3123:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"r"
	.p2align	2, 0x0
.Ltmp3124:
	.cv_def_range	 .Ltmp1307 .Ltmp1317, reg, 360
	.short	.Ltmp3126-.Ltmp3125             # Record length
.Ltmp3125:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp3126:
	.short	.Ltmp3128-.Ltmp3127             # Record length
.Ltmp3127:
	.short	4414                            # Record kind: S_LOCAL
	.long	19                              # TypeIndex
	.short	0                               # Flags
	.asciz	"d"
	.p2align	2, 0x0
.Ltmp3128:
	.cv_def_range	 .Ltmp1312 .Ltmp1313, reg, 337
	.short	.Ltmp3130-.Ltmp3129             # Record length
.Ltmp3129:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	0                               # Flags
	.asciz	"z"
	.p2align	2, 0x0
.Ltmp3130:
	.cv_def_range	 .Ltmp1314 .Ltmp1327, reg, 337
	.short	.Ltmp3132-.Ltmp3131             # Record length
.Ltmp3131:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"L"
	.p2align	2, 0x0
.Ltmp3132:
	.cv_def_range	 .Ltmp1316 .Ltmp1319, reg, 20
	.short	.Ltmp3134-.Ltmp3133             # Record length
.Ltmp3133:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp3134:
	.short	.Ltmp3136-.Ltmp3135             # Record length
.Ltmp3135:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"len"
	.p2align	2, 0x0
.Ltmp3136:
	.cv_def_range	 .Ltmp1318 .Ltmp1321, reg, 362
	.short	2                               # Record length
	.short	6                               # Record kind: S_END
	.short	2                               # Record length
	.short	6                               # Record kind: S_END
	.short	.Ltmp3138-.Ltmp3137             # Record length
.Ltmp3137:
	.short	4355                            # Record kind: S_BLOCK32
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	.Ltmp1413-.Ltmp1389             # Code size
	.secrel32	.Ltmp1389               # Function section relative address
	.secidx	.Lfunc_begin3                   # Function section index
	.byte	0                               # Lexical block name
	.p2align	2, 0x0
.Ltmp3138:
	.short	.Ltmp3140-.Ltmp3139             # Record length
.Ltmp3139:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x07, 0x00                      # Value
	.asciz	"k"                             # Name
	.p2align	2, 0x0
.Ltmp3140:
	.short	.Ltmp3142-.Ltmp3141             # Record length
.Ltmp3141:
	.short	4359                            # Record kind: S_CONSTANT
	.long	117                             # Type
	.byte	0x7f, 0x00                      # Value
	.asciz	"mm"                            # Name
	.p2align	2, 0x0
.Ltmp3142:
	.short	.Ltmp3144-.Ltmp3143             # Record length
.Ltmp3143:
	.short	4414                            # Record kind: S_LOCAL
	.long	4233                            # TypeIndex
	.short	0                               # Flags
	.asciz	"hs"
	.p2align	2, 0x0
.Ltmp3144:
	.cv_def_range	 .Ltmp1390 .Ltmp1405, reg, 329
	.short	.Ltmp3146-.Ltmp3145             # Record length
.Ltmp3145:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp3146:
	.short	.Ltmp3148-.Ltmp3147             # Record length
.Ltmp3147:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp3148:
	.short	.Ltmp3150-.Ltmp3149             # Record length
.Ltmp3149:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"cc"
	.p2align	2, 0x0
.Ltmp3150:
	.cv_def_range	 .Ltmp1395 .Ltmp1398, reg, 18
	.short	.Ltmp3152-.Ltmp3151             # Record length
.Ltmp3151:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3152:
	.short	2                               # Record length
	.short	6                               # Record kind: S_END
	.short	.Ltmp3154-.Ltmp3153             # Record length
.Ltmp3153:
	.short	4355                            # Record kind: S_BLOCK32
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	.Ltmp1439-.Ltmp1426             # Code size
	.secrel32	.Ltmp1426               # Function section relative address
	.secidx	.Lfunc_begin3                   # Function section index
	.byte	0                               # Lexical block name
	.p2align	2, 0x0
.Ltmp3154:
	.short	.Ltmp3156-.Ltmp3155             # Record length
.Ltmp3155:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"best"
	.p2align	2, 0x0
.Ltmp3156:
	.cv_def_range	 .Ltmp1427 .Ltmp1432 .Ltmp1433 .Ltmp1438, reg, 17
	.cv_def_range	 .Ltmp1432 .Ltmp1433, reg, 330
	.short	2                               # Record length
	.short	6                               # Record kind: S_END
	.short	.Ltmp3158-.Ltmp3157             # Record length
.Ltmp3157:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4191                            # Inlinee type index
	.cv_inline_linetable	50 2 24 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3158:
	.short	.Ltmp3160-.Ltmp3159             # Record length
.Ltmp3159:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3160:
	.cv_def_range	 .Ltmp1305 .Ltmp1327, reg_rel, 335, 0, 72
	.short	.Ltmp3162-.Ltmp3161             # Record length
.Ltmp3161:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp3162:
	.cv_def_range	 .Ltmp1305 .Ltmp1326, reg, 330
	.short	.Ltmp3164-.Ltmp3163             # Record length
.Ltmp3163:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3164:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3166-.Ltmp3165             # Record length
.Ltmp3165:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4191                            # Inlinee type index
	.cv_inline_linetable	51 2 24 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3166:
	.short	.Ltmp3168-.Ltmp3167             # Record length
.Ltmp3167:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3168:
	.short	.Ltmp3170-.Ltmp3169             # Record length
.Ltmp3169:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	257                             # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp3170:
	.short	.Ltmp3172-.Ltmp3171             # Record length
.Ltmp3171:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3172:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3174-.Ltmp3173             # Record length
.Ltmp3173:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4192                            # Inlinee type index
	.cv_inline_linetable	52 2 27 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3174:
	.short	.Ltmp3176-.Ltmp3175             # Record length
.Ltmp3175:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	257                             # Flags
	.asciz	"u"
	.p2align	2, 0x0
.Ltmp3176:
	.short	.Ltmp3178-.Ltmp3177             # Record length
.Ltmp3177:
	.short	4414                            # Record kind: S_LOCAL
	.long	17                              # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp3178:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3180-.Ltmp3179             # Record length
.Ltmp3179:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4192                            # Inlinee type index
	.cv_inline_linetable	53 2 27 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3180:
	.short	.Ltmp3182-.Ltmp3181             # Record length
.Ltmp3181:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"u"
	.p2align	2, 0x0
.Ltmp3182:
	.cv_def_range	 .Ltmp1308 .Ltmp1317, reg, 360
	.short	.Ltmp3184-.Ltmp3183             # Record length
.Ltmp3183:
	.short	4414                            # Record kind: S_LOCAL
	.long	17                              # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp3184:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3186-.Ltmp3185             # Record length
.Ltmp3185:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4191                            # Inlinee type index
	.cv_inline_linetable	54 2 24 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3186:
	.short	.Ltmp3188-.Ltmp3187             # Record length
.Ltmp3187:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3188:
	.cv_def_range	 .Ltmp1334 .Ltmp1337, reg_rel, 335, 0, 72
	.short	.Ltmp3190-.Ltmp3189             # Record length
.Ltmp3189:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp3190:
	.cv_def_range	 .Ltmp1334 .Ltmp1336, reg, 328
	.short	.Ltmp3192-.Ltmp3191             # Record length
.Ltmp3191:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3192:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3194-.Ltmp3193             # Record length
.Ltmp3193:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4163                            # Inlinee type index
	.cv_inline_linetable	55 1 90 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3194:
	.short	.Ltmp3196-.Ltmp3195             # Record length
.Ltmp3195:
	.short	4414                            # Record kind: S_LOCAL
	.long	4160                            # TypeIndex
	.short	257                             # Flags
	.asciz	"h"
	.p2align	2, 0x0
.Ltmp3196:
	.short	.Ltmp3198-.Ltmp3197             # Record length
.Ltmp3197:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	257                             # Flags
	.asciz	"ns"
	.p2align	2, 0x0
.Ltmp3198:
	.short	.Ltmp3200-.Ltmp3199             # Record length
.Ltmp3199:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"t"                             # Name
	.p2align	2, 0x0
.Ltmp3200:
	.short	.Ltmp3202-.Ltmp3201             # Record length
.Ltmp3201:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"b"                             # Name
	.p2align	2, 0x0
.Ltmp3202:
	.short	.Ltmp3204-.Ltmp3203             # Record length
.Ltmp3203:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"s"                             # Name
	.p2align	2, 0x0
.Ltmp3204:
	.short	.Ltmp3206-.Ltmp3205             # Record length
.Ltmp3205:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp3206:
	.cv_def_range	 .Ltmp1359 .Ltmp1365, reg, 364
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3208-.Ltmp3207             # Record length
.Ltmp3207:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4163                            # Inlinee type index
	.cv_inline_linetable	56 1 90 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3208:
	.short	.Ltmp3210-.Ltmp3209             # Record length
.Ltmp3209:
	.short	4414                            # Record kind: S_LOCAL
	.long	4160                            # TypeIndex
	.short	257                             # Flags
	.asciz	"h"
	.p2align	2, 0x0
.Ltmp3210:
	.short	.Ltmp3212-.Ltmp3211             # Record length
.Ltmp3211:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	257                             # Flags
	.asciz	"ns"
	.p2align	2, 0x0
.Ltmp3212:
	.short	.Ltmp3214-.Ltmp3213             # Record length
.Ltmp3213:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"t"                             # Name
	.p2align	2, 0x0
.Ltmp3214:
	.short	.Ltmp3216-.Ltmp3215             # Record length
.Ltmp3215:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"b"                             # Name
	.p2align	2, 0x0
.Ltmp3216:
	.short	.Ltmp3218-.Ltmp3217             # Record length
.Ltmp3217:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"s"                             # Name
	.p2align	2, 0x0
.Ltmp3218:
	.short	.Ltmp3220-.Ltmp3219             # Record length
.Ltmp3219:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp3220:
	.cv_def_range	 .Ltmp1372 .Ltmp1378, reg, 364
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3222-.Ltmp3221             # Record length
.Ltmp3221:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4178                            # Inlinee type index
	.cv_inline_linetable	57 1 42 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3222:
	.short	.Ltmp3224-.Ltmp3223             # Record length
.Ltmp3223:
	.short	4414                            # Record kind: S_LOCAL
	.long	4160                            # TypeIndex
	.short	1                               # Flags
	.asciz	"h"
	.p2align	2, 0x0
.Ltmp3224:
	.cv_def_range	 .Ltmp1486 .Ltmp1741 .Ltmp1760 .Ltmp1761, reg, 337
	.short	.Ltmp3226-.Ltmp3225             # Record length
.Ltmp3225:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	1                               # Flags
	.asciz	"ns"
	.p2align	2, 0x0
.Ltmp3226:
	.cv_def_range	 .Ltmp1486 .Ltmp1763, reg, 336
	.short	.Ltmp3228-.Ltmp3227             # Record length
.Ltmp3227:
	.short	4414                            # Record kind: S_LOCAL
	.long	1569                            # TypeIndex
	.short	257                             # Flags
	.asciz	"f"
	.p2align	2, 0x0
.Ltmp3228:
	.short	.Ltmp3230-.Ltmp3229             # Record length
.Ltmp3229:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"tot"                           # Name
	.p2align	2, 0x0
.Ltmp3230:
	.short	.Ltmp3232-.Ltmp3231             # Record length
.Ltmp3231:
	.short	4359                            # Record kind: S_CONSTANT
	.long	18                              # Type
	.byte	0x00, 0x08                      # Value
	.asciz	"sum"                           # Name
	.p2align	2, 0x0
.Ltmp3232:
	.short	.Ltmp3234-.Ltmp3233             # Record length
.Ltmp3233:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"s"                             # Name
	.p2align	2, 0x0
.Ltmp3234:
	.short	.Ltmp3236-.Ltmp3235             # Record length
.Ltmp3235:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"best"
	.p2align	2, 0x0
.Ltmp3236:
	.cv_def_range	 .Ltmp1744 .Ltmp1749 .Ltmp1750 .Ltmp1756 .Ltmp1761 .Ltmp1762, reg, 19
	.cv_def_range	 .Ltmp1749 .Ltmp1750, reg, 337
	.short	.Ltmp3238-.Ltmp3237             # Record length
.Ltmp3237:
	.short	4414                            # Record kind: S_LOCAL
	.long	18                              # TypeIndex
	.short	0                               # Flags
	.asciz	"d"
	.p2align	2, 0x0
.Ltmp3238:
	.cv_def_range	 .Ltmp1755 .Ltmp1758, reg, 18
	.cv_def_range	 .Ltmp1758 .Ltmp1760, reg, 362
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3240-.Ltmp3239             # Record length
.Ltmp3239:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4183                            # Inlinee type index
	.cv_inline_linetable	58 1 56 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3240:
	.short	.Ltmp3242-.Ltmp3241             # Record length
.Ltmp3241:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp3242:
	.cv_def_range	 .Ltmp1764 .Ltmp1781, reg, 330
	.short	.Ltmp3244-.Ltmp3243             # Record length
.Ltmp3243:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"cum"
	.p2align	2, 0x0
.Ltmp3244:
	.cv_def_range	 .Ltmp1764 .Ltmp1781, reg, 361
	.short	.Ltmp3246-.Ltmp3245             # Record length
.Ltmp3245:
	.short	4414                            # Record kind: S_LOCAL
	.long	4229                            # TypeIndex
	.short	0                               # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp3246:
	.cv_def_range	 .Ltmp1764 .Ltmp1766 .Ltmp1772 .Ltmp1781, reg, 339
	.short	.Ltmp3248-.Ltmp3247             # Record length
.Ltmp3247:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"fr"
	.p2align	2, 0x0
.Ltmp3248:
	.cv_def_range	 .Ltmp1764 .Ltmp1769 .Ltmp1770 .Ltmp1778, reg, 362
	.cv_def_range	 .Ltmp1778 .Ltmp1781, reg, 24
	.short	.Ltmp3250-.Ltmp3249             # Record length
.Ltmp3249:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"sh"
	.p2align	2, 0x0
.Ltmp3250:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3252-.Ltmp3251             # Record length
.Ltmp3251:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4190                            # Inlinee type index
	.cv_inline_linetable	59 1 70 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3252:
	.short	.Ltmp3254-.Ltmp3253             # Record length
.Ltmp3253:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3254:
	.cv_def_range	 .Ltmp1805 .Ltmp1831, reg, 366
	.cv_def_range	 .Ltmp1838 .Ltmp1842, reg, 24
	.cv_def_range	 .Ltmp1842 .Ltmp1847, reg, 362
	.short	.Ltmp3256-.Ltmp3255             # Record length
.Ltmp3255:
	.short	4414                            # Record kind: S_LOCAL
	.long	4185                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3256:
	.short	.Ltmp3258-.Ltmp3257             # Record length
.Ltmp3257:
	.short	4414                            # Record kind: S_LOCAL
	.long	4187                            # TypeIndex
	.short	257                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp3258:
	.short	.Ltmp3260-.Ltmp3259             # Record length
.Ltmp3259:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp3260:
	.short	.Ltmp3262-.Ltmp3261             # Record length
.Ltmp3261:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"q"
	.p2align	2, 0x0
.Ltmp3262:
	.cv_def_range	 .Ltmp1810 .Ltmp1819 .Ltmp1826 .Ltmp1831 .Ltmp1843 .Ltmp1848, reg, 24
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3264-.Ltmp3263             # Record length
.Ltmp3263:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4190                            # Inlinee type index
	.cv_inline_linetable	60 1 70 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3264:
	.short	.Ltmp3266-.Ltmp3265             # Record length
.Ltmp3265:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3266:
	.cv_def_range	 .Ltmp1856 .Ltmp1860, reg, 362
	.cv_def_range	 .Ltmp1860 .Ltmp1863, reg, 24
	.short	.Ltmp3268-.Ltmp3267             # Record length
.Ltmp3267:
	.short	4414                            # Record kind: S_LOCAL
	.long	4185                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3268:
	.short	.Ltmp3270-.Ltmp3269             # Record length
.Ltmp3269:
	.short	4414                            # Record kind: S_LOCAL
	.long	4187                            # TypeIndex
	.short	257                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp3270:
	.short	.Ltmp3272-.Ltmp3271             # Record length
.Ltmp3271:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp3272:
	.short	.Ltmp3274-.Ltmp3273             # Record length
.Ltmp3273:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"q"
	.p2align	2, 0x0
.Ltmp3274:
	.cv_def_range	 .Ltmp1862 .Ltmp1867, reg, 20
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3276-.Ltmp3275             # Record length
.Ltmp3275:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4190                            # Inlinee type index
	.cv_inline_linetable	61 1 70 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3276:
	.short	.Ltmp3278-.Ltmp3277             # Record length
.Ltmp3277:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3278:
	.cv_def_range	 .Ltmp1865 .Ltmp1870, reg, 361
	.cv_def_range	 .Ltmp1870 .Ltmp1873, reg, 24
	.short	.Ltmp3280-.Ltmp3279             # Record length
.Ltmp3279:
	.short	4414                            # Record kind: S_LOCAL
	.long	4185                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3280:
	.short	.Ltmp3282-.Ltmp3281             # Record length
.Ltmp3281:
	.short	4414                            # Record kind: S_LOCAL
	.long	4187                            # TypeIndex
	.short	257                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp3282:
	.short	.Ltmp3284-.Ltmp3283             # Record length
.Ltmp3283:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp3284:
	.short	.Ltmp3286-.Ltmp3285             # Record length
.Ltmp3285:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"q"
	.p2align	2, 0x0
.Ltmp3286:
	.cv_def_range	 .Ltmp1872 .Ltmp1877, reg, 20
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3288-.Ltmp3287             # Record length
.Ltmp3287:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4190                            # Inlinee type index
	.cv_inline_linetable	62 1 70 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3288:
	.short	.Ltmp3290-.Ltmp3289             # Record length
.Ltmp3289:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3290:
	.cv_def_range	 .Ltmp1875 .Ltmp1880, reg, 360
	.cv_def_range	 .Ltmp1880 .Ltmp1883, reg, 24
	.short	.Ltmp3292-.Ltmp3291             # Record length
.Ltmp3291:
	.short	4414                            # Record kind: S_LOCAL
	.long	4185                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3292:
	.short	.Ltmp3294-.Ltmp3293             # Record length
.Ltmp3293:
	.short	4414                            # Record kind: S_LOCAL
	.long	4187                            # TypeIndex
	.short	257                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp3294:
	.short	.Ltmp3296-.Ltmp3295             # Record length
.Ltmp3295:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp3296:
	.short	.Ltmp3298-.Ltmp3297             # Record length
.Ltmp3297:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"q"
	.p2align	2, 0x0
.Ltmp3298:
	.cv_def_range	 .Ltmp1882 .Ltmp1887, reg, 20
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3300-.Ltmp3299             # Record length
.Ltmp3299:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4190                            # Inlinee type index
	.cv_inline_linetable	63 1 70 .Lfunc_begin3 .Lfunc_end3
	.p2align	2, 0x0
.Ltmp3300:
	.short	.Ltmp3302-.Ltmp3301             # Record length
.Ltmp3301:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3302:
	.cv_def_range	 .Ltmp1885 .Ltmp1890, reg, 18
	.cv_def_range	 .Ltmp1890 .Ltmp1893, reg, 24
	.short	.Ltmp3304-.Ltmp3303             # Record length
.Ltmp3303:
	.short	4414                            # Record kind: S_LOCAL
	.long	4185                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3304:
	.short	.Ltmp3306-.Ltmp3305             # Record length
.Ltmp3305:
	.short	4414                            # Record kind: S_LOCAL
	.long	4187                            # TypeIndex
	.short	257                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp3306:
	.short	.Ltmp3308-.Ltmp3307             # Record length
.Ltmp3307:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp3308:
	.short	.Ltmp3310-.Ltmp3309             # Record length
.Ltmp3309:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"q"
	.p2align	2, 0x0
.Ltmp3310:
	.cv_def_range	 .Ltmp1892 .Ltmp1896, reg, 20
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	2                               # Record length
	.short	4431                            # Record kind: S_PROC_ID_END
.Ltmp3026:
	.p2align	2, 0x0
	.cv_linetable	49, enc_block16, .Lfunc_end3
	.long	241                             # Symbol subsection for ilog2q
	.long	.Ltmp3312-.Ltmp3311             # Subsection size
.Ltmp3311:
	.short	.Ltmp3314-.Ltmp3313             # Record length
.Ltmp3313:
	.short	4422                            # Record kind: S_LPROC32_ID
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	0                               # PtrNext
	.long	.Lfunc_end4-ilog2q              # Code size
	.long	0                               # Offset after prologue
	.long	0                               # Offset before epilogue
	.long	4235                            # Function type index
	.secrel32	ilog2q                  # Function section relative address
	.secidx	ilog2q                          # Function section index
	.byte	129                             # Flags
	.asciz	"ilog2q"                        # Function name
	.p2align	2, 0x0
.Ltmp3314:
	.short	.Ltmp3316-.Ltmp3315             # Record length
.Ltmp3315:
	.short	4114                            # Record kind: S_FRAMEPROC
	.long	8                               # FrameSize
	.long	0                               # Padding
	.long	0                               # Offset of padding
	.long	0                               # Bytes of callee saved registers
	.long	0                               # Exception handler offset
	.short	0                               # Exception handler section
	.long	1220608                         # Flags (defines frame register)
	.p2align	2, 0x0
.Ltmp3316:
	.short	.Ltmp3318-.Ltmp3317             # Record length
.Ltmp3317:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3318:
	.cv_def_range	 .Lfunc_begin4 .Ltmp1919, reg, 18
	.short	.Ltmp3320-.Ltmp3319             # Record length
.Ltmp3319:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x1f, 0x00                      # Value
	.asciz	"e"                             # Name
	.p2align	2, 0x0
.Ltmp3320:
	.short	.Ltmp3322-.Ltmp3321             # Record length
.Ltmp3321:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	0                               # Flags
	.asciz	"x"
	.p2align	2, 0x0
.Ltmp3322:
	.cv_def_range	 .Ltmp1920 .Ltmp1921 .Ltmp1930 .Ltmp1931 .Ltmp1934 .Ltmp1936 .Ltmp1944 .Ltmp1945 .Ltmp1948 .Ltmp1950 .Ltmp1958 .Ltmp1959 .Ltmp1962 .Ltmp1964 .Ltmp1972 .Ltmp1973, reg, 331
	.cv_def_range	 .Ltmp1923 .Ltmp1924 .Ltmp1927 .Ltmp1929 .Ltmp1937 .Ltmp1938 .Ltmp1941 .Ltmp1943 .Ltmp1951 .Ltmp1952 .Ltmp1955 .Ltmp1957 .Ltmp1965 .Ltmp1966 .Ltmp1969 .Ltmp1971, reg, 336
	.short	.Ltmp3324-.Ltmp3323             # Record length
.Ltmp3323:
	.short	4359                            # Record kind: S_CONSTANT
	.long	117                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"fr"                            # Name
	.p2align	2, 0x0
.Ltmp3324:
	.short	.Ltmp3326-.Ltmp3325             # Record length
.Ltmp3325:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x10, 0x00                      # Value
	.asciz	"b"                             # Name
	.p2align	2, 0x0
.Ltmp3326:
	.short	2                               # Record length
	.short	4431                            # Record kind: S_PROC_ID_END
.Ltmp3312:
	.p2align	2, 0x0
	.cv_linetable	64, ilog2q, .Lfunc_end4
	.long	241                             # Symbol subsection for dec_block16
	.long	.Ltmp3328-.Ltmp3327             # Subsection size
.Ltmp3327:
	.short	.Ltmp3330-.Ltmp3329             # Record length
.Ltmp3329:
	.short	4422                            # Record kind: S_LPROC32_ID
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	0                               # PtrNext
	.long	.Lfunc_end5-dec_block16         # Code size
	.long	0                               # Offset after prologue
	.long	0                               # Offset before epilogue
	.long	4236                            # Function type index
	.secrel32	dec_block16             # Function section relative address
	.secidx	dec_block16                     # Function section index
	.byte	129                             # Flags
	.asciz	"dec_block16"                   # Function name
	.p2align	2, 0x0
.Ltmp3330:
	.short	.Ltmp3332-.Ltmp3331             # Record length
.Ltmp3331:
	.short	4114                            # Record kind: S_FRAMEPROC
	.long	976                             # FrameSize
	.long	0                               # Padding
	.long	0                               # Offset of padding
	.long	56                              # Bytes of callee saved registers
	.long	0                               # Exception handler offset
	.short	0                               # Exception handler section
	.long	1220608                         # Flags (defines frame register)
	.p2align	2, 0x0
.Ltmp3332:
	.short	.Ltmp3334-.Ltmp3333             # Record length
.Ltmp3333:
	.short	4456                            # Record kind: S_INLINEES
	.long	5                               # Count
	.long	4169                            # Inlinee
	.long	4191                            # Inlinee
	.long	4192                            # Inlinee
	.long	4193                            # Inlinee
	.long	4194                            # Inlinee
	.p2align	2, 0x0
.Ltmp3334:
	.short	.Ltmp3336-.Ltmp3335             # Record length
.Ltmp3335:
	.short	4414                            # Record kind: S_LOCAL
	.long	4111                            # TypeIndex
	.short	1                               # Flags
	.asciz	"S"
	.p2align	2, 0x0
.Ltmp3336:
	.cv_def_range	 .Lfunc_begin5 .Ltmp2008 .Ltmp2048 .Ltmp2049, reg, 330
	.cv_def_range	 .Ltmp2008 .Ltmp2048, frame_ptr_rel, 696
	.short	.Ltmp3338-.Ltmp3337             # Record length
.Ltmp3337:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"in"
	.p2align	2, 0x0
.Ltmp3338:
	.cv_def_range	 .Lfunc_begin5 .Ltmp1985, reg, 331
	.cv_def_range	 .Ltmp1985 .Ltmp2192 .Ltmp2211 .Ltmp2231, reg, 333
	.short	.Ltmp3340-.Ltmp3339             # Record length
.Ltmp3339:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"R"
	.p2align	2, 0x0
.Ltmp3340:
	.cv_def_range	 .Lfunc_begin5 .Ltmp1981, reg, 336
	.cv_def_range	 .Ltmp1981 .Lfunc_end5, frame_ptr_rel, 720
	.short	.Ltmp3342-.Ltmp3341             # Record length
.Ltmp3341:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"X"
	.p2align	2, 0x0
.Ltmp3342:
	.cv_def_range	 .Lfunc_begin5 .Ltmp1985, reg, 337
	.cv_def_range	 .Ltmp1985 .Ltmp2006, reg, 340
	.cv_def_range	 .Ltmp2006 .Lfunc_end5, frame_ptr_rel, 688
	.short	.Ltmp3344-.Ltmp3343             # Record length
.Ltmp3343:
	.short	4414                            # Record kind: S_LOCAL
	.long	4141                            # TypeIndex
	.short	1                               # Flags
	.asciz	"T"
	.p2align	2, 0x0
.Ltmp3344:
	.cv_def_range	 .Ltmp1980 .Lfunc_end5, frame_ptr_rel, 944
	.short	.Ltmp3346-.Ltmp3345             # Record length
.Ltmp3345:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"n"
	.p2align	2, 0x0
.Ltmp3346:
	.cv_def_range	 .Ltmp1980 .Lfunc_end5, frame_ptr_rel, 952
	.short	.Ltmp3348-.Ltmp3347             # Record length
.Ltmp3347:
	.short	4414                            # Record kind: S_LOCAL
	.long	4225                            # TypeIndex
	.short	0                               # Flags
	.asciz	"x"
	.p2align	2, 0x0
.Ltmp3348:
	.cv_def_range	 .Ltmp1982 .Ltmp2232, frame_ptr_rel, -96
	.short	.Ltmp3350-.Ltmp3349             # Record length
.Ltmp3349:
	.short	4414                            # Record kind: S_LOCAL
	.long	4222                            # TypeIndex
	.short	0                               # Flags
	.asciz	"map"
	.p2align	2, 0x0
.Ltmp3350:
	.cv_def_range	 .Ltmp1982 .Ltmp2232, frame_ptr_rel, 416
	.short	.Ltmp3352-.Ltmp3351             # Record length
.Ltmp3351:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x02, 0x00                      # Value
	.asciz	"o"                             # Name
	.p2align	2, 0x0
.Ltmp3352:
	.short	.Ltmp3354-.Ltmp3353             # Record length
.Ltmp3353:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	256                             # Flags
	.asciz	"mode"
	.p2align	2, 0x0
.Ltmp3354:
	.short	.Ltmp3356-.Ltmp3355             # Record length
.Ltmp3355:
	.short	4414                            # Record kind: S_LOCAL
	.long	4141                            # TypeIndex
	.short	0                               # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp3356:
	.cv_def_range	 .Ltmp2002 .Ltmp2003, reg, 328
	.cv_def_range	 .Ltmp2007 .Lfunc_end5, frame_ptr_rel, 704
	.short	.Ltmp3358-.Ltmp3357             # Record length
.Ltmp3357:
	.short	4414                            # Record kind: S_LOCAL
	.long	4230                            # TypeIndex
	.short	0                               # Flags
	.asciz	"dt"
	.p2align	2, 0x0
.Ltmp3358:
	.cv_def_range	 .Ltmp2049 .Ltmp2087 .Ltmp2094 .Ltmp2095, reg, 330
	.cv_def_range	 .Ltmp2095 .Ltmp2189, frame_ptr_rel, 696
	.short	.Ltmp3360-.Ltmp3359             # Record length
.Ltmp3359:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"j"                             # Name
	.p2align	2, 0x0
.Ltmp3360:
	.short	.Ltmp3362-.Ltmp3361             # Record length
.Ltmp3361:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"used"
	.p2align	2, 0x0
.Ltmp3362:
	.short	.Ltmp3364-.Ltmp3363             # Record length
.Ltmp3363:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"u"                             # Name
	.p2align	2, 0x0
.Ltmp3364:
	.short	.Ltmp3366-.Ltmp3365             # Record length
.Ltmp3365:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"s"                             # Name
	.p2align	2, 0x0
.Ltmp3366:
	.short	.Ltmp3368-.Ltmp3367             # Record length
.Ltmp3367:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	256                             # Flags
	.asciz	"c"
	.p2align	2, 0x0
.Ltmp3368:
	.short	.Ltmp3370-.Ltmp3369             # Record length
.Ltmp3369:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"len"
	.p2align	2, 0x0
.Ltmp3370:
	.short	.Ltmp3372-.Ltmp3371             # Record length
.Ltmp3371:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	0                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3372:
	.cv_def_range	 .Ltmp2052 .Ltmp2096 .Ltmp2115 .Ltmp2140 .Ltmp2189 .Ltmp2192 .Ltmp2211 .Ltmp2224, reg, 338
	.cv_def_range	 .Ltmp2103 .Ltmp2115, reg, 328
	.cv_def_range	 .Ltmp2150 .Ltmp2161, reg, 331
	.cv_def_range	 .Ltmp2171 .Ltmp2181, reg, 330
	.short	.Ltmp3374-.Ltmp3373             # Record length
.Ltmp3373:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	0                               # Flags
	.asciz	"raw"
	.p2align	2, 0x0
.Ltmp3374:
	.cv_def_range	 .Ltmp2088 .Ltmp2094 .Ltmp2189 .Lfunc_end5, reg, 331
	.short	.Ltmp3376-.Ltmp3375             # Record length
.Ltmp3375:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"x0"
	.p2align	2, 0x0
.Ltmp3376:
	.cv_def_range	 .Ltmp2053 .Ltmp2062 .Ltmp2094 .Ltmp2096 .Ltmp2100 .Ltmp2133, reg, 367
	.short	.Ltmp3378-.Ltmp3377             # Record length
.Ltmp3377:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"x1"
	.p2align	2, 0x0
.Ltmp3378:
	.cv_def_range	 .Ltmp2054 .Ltmp2062 .Ltmp2094 .Ltmp2096 .Ltmp2101 .Ltmp2155, reg, 363
	.short	.Ltmp3380-.Ltmp3379             # Record length
.Ltmp3379:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"x2"
	.p2align	2, 0x0
.Ltmp3380:
	.cv_def_range	 .Ltmp2055 .Ltmp2062 .Ltmp2094 .Ltmp2096 .Ltmp2102 .Ltmp2176, reg, 361
	.short	.Ltmp3382-.Ltmp3381             # Record length
.Ltmp3381:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"x3"
	.p2align	2, 0x0
.Ltmp3382:
	.cv_def_range	 .Ltmp2056 .Ltmp2060 .Ltmp2094 .Ltmp2108 .Ltmp2117 .Ltmp2189, reg, 365
	.short	.Ltmp3384-.Ltmp3383             # Record length
.Ltmp3383:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"i"                             # Name
	.p2align	2, 0x0
.Ltmp3384:
	.short	.Ltmp3386-.Ltmp3385             # Record length
.Ltmp3385:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"e"
	.p2align	2, 0x0
.Ltmp3386:
	.short	.Ltmp3388-.Ltmp3387             # Record length
.Ltmp3387:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3388:
	.short	.Ltmp3390-.Ltmp3389             # Record length
.Ltmp3389:
	.short	4355                            # Record kind: S_BLOCK32
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	.Ltmp2001-.Ltmp1987             # Code size
	.secrel32	.Ltmp1987               # Function section relative address
	.secidx	.Lfunc_begin5                   # Function section index
	.byte	0                               # Lexical block name
	.p2align	2, 0x0
.Ltmp3390:
	.short	.Ltmp3392-.Ltmp3391             # Record length
.Ltmp3391:
	.short	4414                            # Record kind: S_LOCAL
	.long	116                             # TypeIndex
	.short	0                               # Flags
	.asciz	"ncls"
	.p2align	2, 0x0
.Ltmp3392:
	.cv_def_range	 .Ltmp1988 .Ltmp2001, reg, 17
	.short	2                               # Record length
	.short	6                               # Record kind: S_END
	.short	.Ltmp3394-.Ltmp3393             # Record length
.Ltmp3393:
	.short	4355                            # Record kind: S_BLOCK32
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	.Ltmp2048-.Ltmp2013             # Code size
	.secrel32	.Ltmp2013               # Function section relative address
	.secidx	.Lfunc_begin5                   # Function section index
	.byte	0                               # Lexical block name
	.p2align	2, 0x0
.Ltmp3394:
	.short	.Ltmp3396-.Ltmp3395             # Record length
.Ltmp3395:
	.short	4414                            # Record kind: S_LOCAL
	.long	4221                            # TypeIndex
	.short	0                               # Flags
	.asciz	"fq"
	.p2align	2, 0x0
.Ltmp3396:
	.cv_def_range	 .Ltmp2013 .Ltmp2048, frame_ptr_rel, -96
	.short	.Ltmp3398-.Ltmp3397             # Record length
.Ltmp3397:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"cum"                           # Name
	.p2align	2, 0x0
.Ltmp3398:
	.short	.Ltmp3400-.Ltmp3399             # Record length
.Ltmp3399:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"k"
	.p2align	2, 0x0
.Ltmp3400:
	.short	.Ltmp3402-.Ltmp3401             # Record length
.Ltmp3401:
	.short	4414                            # Record kind: S_LOCAL
	.long	4231                            # TypeIndex
	.short	256                             # Flags
	.asciz	"d"
	.p2align	2, 0x0
.Ltmp3402:
	.short	.Ltmp3404-.Ltmp3403             # Record length
.Ltmp3403:
	.short	4359                            # Record kind: S_CONSTANT
	.long	116                             # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"q"                             # Name
	.p2align	2, 0x0
.Ltmp3404:
	.short	2                               # Record length
	.short	6                               # Record kind: S_END
	.short	.Ltmp3406-.Ltmp3405             # Record length
.Ltmp3405:
	.short	4355                            # Record kind: S_BLOCK32
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	.Ltmp2210-.Ltmp2190             # Code size
	.secrel32	.Ltmp2190               # Function section relative address
	.secidx	.Lfunc_begin5                   # Function section index
	.byte	0                               # Lexical block name
	.p2align	2, 0x0
.Ltmp3406:
	.short	.Ltmp3408-.Ltmp3407             # Record length
.Ltmp3407:
	.short	4359                            # Record kind: S_CONSTANT
	.long	35                              # Type
	.byte	0x00, 0x00                      # Value
	.asciz	"bp"                            # Name
	.p2align	2, 0x0
.Ltmp3408:
	.short	.Ltmp3410-.Ltmp3409             # Record length
.Ltmp3409:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"r"
	.p2align	2, 0x0
.Ltmp3410:
	.short	.Ltmp3412-.Ltmp3411             # Record length
.Ltmp3411:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"L"
	.p2align	2, 0x0
.Ltmp3412:
	.short	.Ltmp3414-.Ltmp3413             # Record length
.Ltmp3413:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"nz"
	.p2align	2, 0x0
.Ltmp3414:
	.short	.Ltmp3416-.Ltmp3415             # Record length
.Ltmp3415:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"ln"
	.p2align	2, 0x0
.Ltmp3416:
	.short	.Ltmp3418-.Ltmp3417             # Record length
.Ltmp3417:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	256                             # Flags
	.asciz	"w"
	.p2align	2, 0x0
.Ltmp3418:
	.short	.Ltmp3420-.Ltmp3419             # Record length
.Ltmp3419:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	256                             # Flags
	.asciz	"z"
	.p2align	2, 0x0
.Ltmp3420:
	.short	.Ltmp3422-.Ltmp3421             # Record length
.Ltmp3421:
	.short	4414                            # Record kind: S_LOCAL
	.long	19                              # TypeIndex
	.short	256                             # Flags
	.asciz	"d"
	.p2align	2, 0x0
.Ltmp3422:
	.short	2                               # Record length
	.short	6                               # Record kind: S_END
	.short	.Ltmp3424-.Ltmp3423             # Record length
.Ltmp3423:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4191                            # Inlinee type index
	.cv_inline_linetable	66 2 24 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3424:
	.short	.Ltmp3426-.Ltmp3425             # Record length
.Ltmp3425:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3426:
	.cv_def_range	 .Ltmp2062 .Ltmp2065, frame_ptr_rel, 720
	.short	.Ltmp3428-.Ltmp3427             # Record length
.Ltmp3427:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp3428:
	.cv_def_range	 .Ltmp2062 .Ltmp2065, reg, 329
	.short	.Ltmp3430-.Ltmp3429             # Record length
.Ltmp3429:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3430:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3432-.Ltmp3431             # Record length
.Ltmp3431:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4169                            # Inlinee type index
	.cv_inline_linetable	67 1 77 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3432:
	.short	.Ltmp3434-.Ltmp3433             # Record length
.Ltmp3433:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3434:
	.cv_def_range	 .Ltmp2072 .Ltmp2072 .Ltmp2077 .Ltmp2080, reg, 361
	.short	.Ltmp3436-.Ltmp3435             # Record length
.Ltmp3435:
	.short	4414                            # Record kind: S_LOCAL
	.long	4164                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3436:
	.short	.Ltmp3438-.Ltmp3437             # Record length
.Ltmp3437:
	.short	4414                            # Record kind: S_LOCAL
	.long	4166                            # TypeIndex
	.short	1                               # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp3438:
	.cv_def_range	 .Ltmp2066 .Ltmp2069, reg, 342
	.short	.Ltmp3440-.Ltmp3439             # Record length
.Ltmp3439:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	257                             # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp3440:
	.short	.Ltmp3442-.Ltmp3441             # Record length
.Ltmp3441:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp3442:
	.cv_def_range	 .Ltmp2067 .Ltmp2071, reg, 361
	.short	.Ltmp3444-.Ltmp3443             # Record length
.Ltmp3443:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp3444:
	.short	.Ltmp3446-.Ltmp3445             # Record length
.Ltmp3445:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"fc"
	.p2align	2, 0x0
.Ltmp3446:
	.cv_def_range	 .Ltmp2069 .Ltmp2070, reg, 366
	.short	.Ltmp3448-.Ltmp3447             # Record length
.Ltmp3447:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"w"
	.p2align	2, 0x0
.Ltmp3448:
	.short	.Ltmp3450-.Ltmp3449             # Record length
.Ltmp3449:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp3450:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3452-.Ltmp3451             # Record length
.Ltmp3451:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4191                            # Inlinee type index
	.cv_inline_linetable	68 2 24 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3452:
	.short	.Ltmp3454-.Ltmp3453             # Record length
.Ltmp3453:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3454:
	.cv_def_range	 .Ltmp2096 .Ltmp2099, frame_ptr_rel, 720
	.short	.Ltmp3456-.Ltmp3455             # Record length
.Ltmp3455:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	257                             # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp3456:
	.short	.Ltmp3458-.Ltmp3457             # Record length
.Ltmp3457:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3458:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3460-.Ltmp3459             # Record length
.Ltmp3459:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4169                            # Inlinee type index
	.cv_inline_linetable	69 1 77 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3460:
	.short	.Ltmp3462-.Ltmp3461             # Record length
.Ltmp3461:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3462:
	.cv_def_range	 .Ltmp2104 .Ltmp2108 .Ltmp2116 .Ltmp2120, reg, 365
	.cv_def_range	 .Ltmp2111 .Ltmp2114, reg, 19
	.short	.Ltmp3464-.Ltmp3463             # Record length
.Ltmp3463:
	.short	4414                            # Record kind: S_LOCAL
	.long	4164                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3464:
	.short	.Ltmp3466-.Ltmp3465             # Record length
.Ltmp3465:
	.short	4414                            # Record kind: S_LOCAL
	.long	4166                            # TypeIndex
	.short	1                               # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp3466:
	.cv_def_range	 .Ltmp2104 .Ltmp2107, reg, 338
	.short	.Ltmp3468-.Ltmp3467             # Record length
.Ltmp3467:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	257                             # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp3468:
	.short	.Ltmp3470-.Ltmp3469             # Record length
.Ltmp3469:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp3470:
	.cv_def_range	 .Ltmp2105 .Ltmp2110, reg, 19
	.short	.Ltmp3472-.Ltmp3471             # Record length
.Ltmp3471:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp3472:
	.short	.Ltmp3474-.Ltmp3473             # Record length
.Ltmp3473:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"fc"
	.p2align	2, 0x0
.Ltmp3474:
	.cv_def_range	 .Ltmp2107 .Ltmp2109, reg, 362
	.short	.Ltmp3476-.Ltmp3475             # Record length
.Ltmp3475:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"w"
	.p2align	2, 0x0
.Ltmp3476:
	.short	.Ltmp3478-.Ltmp3477             # Record length
.Ltmp3477:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp3478:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3480-.Ltmp3479             # Record length
.Ltmp3479:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4191                            # Inlinee type index
	.cv_inline_linetable	70 2 24 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3480:
	.short	.Ltmp3482-.Ltmp3481             # Record length
.Ltmp3481:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3482:
	.cv_def_range	 .Ltmp2124 .Ltmp2127, frame_ptr_rel, 720
	.short	.Ltmp3484-.Ltmp3483             # Record length
.Ltmp3483:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp3484:
	.cv_def_range	 .Ltmp2124 .Ltmp2127, reg, 336
	.short	.Ltmp3486-.Ltmp3485             # Record length
.Ltmp3485:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3486:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3488-.Ltmp3487             # Record length
.Ltmp3487:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4169                            # Inlinee type index
	.cv_inline_linetable	71 1 77 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3488:
	.short	.Ltmp3490-.Ltmp3489             # Record length
.Ltmp3489:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3490:
	.cv_def_range	 .Ltmp2129 .Ltmp2133, reg, 367
	.cv_def_range	 .Ltmp2136 .Ltmp2140, reg, 20
	.short	.Ltmp3492-.Ltmp3491             # Record length
.Ltmp3491:
	.short	4414                            # Record kind: S_LOCAL
	.long	4164                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3492:
	.short	.Ltmp3494-.Ltmp3493             # Record length
.Ltmp3493:
	.short	4414                            # Record kind: S_LOCAL
	.long	4166                            # TypeIndex
	.short	1                               # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp3494:
	.cv_def_range	 .Ltmp2129 .Ltmp2132, reg, 328
	.short	.Ltmp3496-.Ltmp3495             # Record length
.Ltmp3495:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	257                             # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp3496:
	.short	.Ltmp3498-.Ltmp3497             # Record length
.Ltmp3497:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp3498:
	.cv_def_range	 .Ltmp2130 .Ltmp2135, reg, 20
	.short	.Ltmp3500-.Ltmp3499             # Record length
.Ltmp3499:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp3500:
	.short	.Ltmp3502-.Ltmp3501             # Record length
.Ltmp3501:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"fc"
	.p2align	2, 0x0
.Ltmp3502:
	.cv_def_range	 .Ltmp2132 .Ltmp2134, reg, 17
	.short	.Ltmp3504-.Ltmp3503             # Record length
.Ltmp3503:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"w"
	.p2align	2, 0x0
.Ltmp3504:
	.short	.Ltmp3506-.Ltmp3505             # Record length
.Ltmp3505:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp3506:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3508-.Ltmp3507             # Record length
.Ltmp3507:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4191                            # Inlinee type index
	.cv_inline_linetable	72 2 24 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3508:
	.short	.Ltmp3510-.Ltmp3509             # Record length
.Ltmp3509:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3510:
	.cv_def_range	 .Ltmp2145 .Ltmp2148, frame_ptr_rel, 720
	.short	.Ltmp3512-.Ltmp3511             # Record length
.Ltmp3511:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	257                             # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp3512:
	.short	.Ltmp3514-.Ltmp3513             # Record length
.Ltmp3513:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3514:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3516-.Ltmp3515             # Record length
.Ltmp3515:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4169                            # Inlinee type index
	.cv_inline_linetable	73 1 77 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3516:
	.short	.Ltmp3518-.Ltmp3517             # Record length
.Ltmp3517:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3518:
	.cv_def_range	 .Ltmp2151 .Ltmp2155, reg, 363
	.cv_def_range	 .Ltmp2158 .Ltmp2161, reg, 362
	.short	.Ltmp3520-.Ltmp3519             # Record length
.Ltmp3519:
	.short	4414                            # Record kind: S_LOCAL
	.long	4164                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3520:
	.short	.Ltmp3522-.Ltmp3521             # Record length
.Ltmp3521:
	.short	4414                            # Record kind: S_LOCAL
	.long	4166                            # TypeIndex
	.short	1                               # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp3522:
	.cv_def_range	 .Ltmp2151 .Ltmp2154, reg, 328
	.short	.Ltmp3524-.Ltmp3523             # Record length
.Ltmp3523:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	257                             # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp3524:
	.short	.Ltmp3526-.Ltmp3525             # Record length
.Ltmp3525:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp3526:
	.cv_def_range	 .Ltmp2152 .Ltmp2157, reg, 362
	.short	.Ltmp3528-.Ltmp3527             # Record length
.Ltmp3527:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp3528:
	.short	.Ltmp3530-.Ltmp3529             # Record length
.Ltmp3529:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"fc"
	.p2align	2, 0x0
.Ltmp3530:
	.cv_def_range	 .Ltmp2154 .Ltmp2156, reg, 17
	.short	.Ltmp3532-.Ltmp3531             # Record length
.Ltmp3531:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"w"
	.p2align	2, 0x0
.Ltmp3532:
	.short	.Ltmp3534-.Ltmp3533             # Record length
.Ltmp3533:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp3534:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3536-.Ltmp3535             # Record length
.Ltmp3535:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4191                            # Inlinee type index
	.cv_inline_linetable	74 2 24 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3536:
	.short	.Ltmp3538-.Ltmp3537             # Record length
.Ltmp3537:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3538:
	.cv_def_range	 .Ltmp2166 .Ltmp2169, frame_ptr_rel, 720
	.short	.Ltmp3540-.Ltmp3539             # Record length
.Ltmp3539:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	257                             # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp3540:
	.short	.Ltmp3542-.Ltmp3541             # Record length
.Ltmp3541:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3542:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3544-.Ltmp3543             # Record length
.Ltmp3543:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4169                            # Inlinee type index
	.cv_inline_linetable	75 1 77 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3544:
	.short	.Ltmp3546-.Ltmp3545             # Record length
.Ltmp3545:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	1                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3546:
	.cv_def_range	 .Ltmp2172 .Ltmp2176, reg, 361
	.cv_def_range	 .Ltmp2179 .Ltmp2183, reg, 366
	.short	.Ltmp3548-.Ltmp3547             # Record length
.Ltmp3547:
	.short	4414                            # Record kind: S_LOCAL
	.long	4164                            # TypeIndex
	.short	257                             # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3548:
	.short	.Ltmp3550-.Ltmp3549             # Record length
.Ltmp3549:
	.short	4414                            # Record kind: S_LOCAL
	.long	4166                            # TypeIndex
	.short	1                               # Flags
	.asciz	"t"
	.p2align	2, 0x0
.Ltmp3550:
	.cv_def_range	 .Ltmp2172 .Ltmp2175, reg, 331
	.short	.Ltmp3552-.Ltmp3551             # Record length
.Ltmp3551:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	257                             # Flags
	.asciz	"sym"
	.p2align	2, 0x0
.Ltmp3552:
	.short	.Ltmp3554-.Ltmp3553             # Record length
.Ltmp3553:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"m"
	.p2align	2, 0x0
.Ltmp3554:
	.cv_def_range	 .Ltmp2173 .Ltmp2178, reg, 366
	.short	.Ltmp3556-.Ltmp3555             # Record length
.Ltmp3555:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp3556:
	.short	.Ltmp3558-.Ltmp3557             # Record length
.Ltmp3557:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	0                               # Flags
	.asciz	"fc"
	.p2align	2, 0x0
.Ltmp3558:
	.cv_def_range	 .Ltmp2175 .Ltmp2177, reg, 19
	.short	.Ltmp3560-.Ltmp3559             # Record length
.Ltmp3559:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"w"
	.p2align	2, 0x0
.Ltmp3560:
	.short	.Ltmp3562-.Ltmp3561             # Record length
.Ltmp3561:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	256                             # Flags
	.asciz	"lt"
	.p2align	2, 0x0
.Ltmp3562:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3564-.Ltmp3563             # Record length
.Ltmp3563:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4193                            # Inlinee type index
	.cv_inline_linetable	76 2 28 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3564:
	.short	.Ltmp3566-.Ltmp3565             # Record length
.Ltmp3565:
	.short	4414                            # Record kind: S_LOCAL
	.long	19                              # TypeIndex
	.short	257                             # Flags
	.asciz	"o"
	.p2align	2, 0x0
.Ltmp3566:
	.short	.Ltmp3568-.Ltmp3567             # Record length
.Ltmp3567:
	.short	4414                            # Record kind: S_LOCAL
	.long	17                              # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp3568:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3570-.Ltmp3569             # Record length
.Ltmp3569:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4194                            # Inlinee type index
	.cv_inline_linetable	77 2 25 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3570:
	.short	.Ltmp3572-.Ltmp3571             # Record length
.Ltmp3571:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3572:
	.cv_def_range	 .Ltmp2194 .Ltmp2197, reg, 330
	.short	.Ltmp3574-.Ltmp3573             # Record length
.Ltmp3573:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp3574:
	.cv_def_range	 .Ltmp2194 .Ltmp2196, reg, 328
	.short	.Ltmp3576-.Ltmp3575             # Record length
.Ltmp3575:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	257                             # Flags
	.asciz	"x"
	.p2align	2, 0x0
.Ltmp3576:
	.short	.Ltmp3578-.Ltmp3577             # Record length
.Ltmp3577:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	0                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3578:
	.cv_def_range	 .Ltmp2194 .Ltmp2197, reg, 355
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3580-.Ltmp3579             # Record length
.Ltmp3579:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4191                            # Inlinee type index
	.cv_inline_linetable	78 2 24 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3580:
	.short	.Ltmp3582-.Ltmp3581             # Record length
.Ltmp3581:
	.short	4414                            # Record kind: S_LOCAL
	.long	4103                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3582:
	.cv_def_range	 .Ltmp2197 .Ltmp2202, frame_ptr_rel, 720
	.short	.Ltmp3584-.Ltmp3583             # Record length
.Ltmp3583:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp3584:
	.cv_def_range	 .Ltmp2197 .Ltmp2202, reg, 328
	.short	.Ltmp3586-.Ltmp3585             # Record length
.Ltmp3585:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	256                             # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3586:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3588-.Ltmp3587             # Record length
.Ltmp3587:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4192                            # Inlinee type index
	.cv_inline_linetable	79 2 27 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3588:
	.short	.Ltmp3590-.Ltmp3589             # Record length
.Ltmp3589:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	257                             # Flags
	.asciz	"u"
	.p2align	2, 0x0
.Ltmp3590:
	.short	.Ltmp3592-.Ltmp3591             # Record length
.Ltmp3591:
	.short	4414                            # Record kind: S_LOCAL
	.long	17                              # TypeIndex
	.short	256                             # Flags
	.asciz	"s"
	.p2align	2, 0x0
.Ltmp3592:
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	.Ltmp3594-.Ltmp3593             # Record length
.Ltmp3593:
	.short	4429                            # Record kind: S_INLINESITE
	.long	0                               # PtrParent
	.long	0                               # PtrEnd
	.long	4194                            # Inlinee type index
	.cv_inline_linetable	80 2 25 .Lfunc_begin5 .Lfunc_end5
	.p2align	2, 0x0
.Ltmp3594:
	.short	.Ltmp3596-.Ltmp3595             # Record length
.Ltmp3595:
	.short	4414                            # Record kind: S_LOCAL
	.long	1568                            # TypeIndex
	.short	1                               # Flags
	.asciz	"p"
	.p2align	2, 0x0
.Ltmp3596:
	.cv_def_range	 .Ltmp2228 .Ltmp2231, reg, 330
	.short	.Ltmp3598-.Ltmp3597             # Record length
.Ltmp3597:
	.short	4414                            # Record kind: S_LOCAL
	.long	35                              # TypeIndex
	.short	1                               # Flags
	.asciz	"i"
	.p2align	2, 0x0
.Ltmp3598:
	.cv_def_range	 .Ltmp2228 .Ltmp2230, reg, 336
	.short	.Ltmp3600-.Ltmp3599             # Record length
.Ltmp3599:
	.short	4414                            # Record kind: S_LOCAL
	.long	117                             # TypeIndex
	.short	257                             # Flags
	.asciz	"x"
	.p2align	2, 0x0
.Ltmp3600:
	.short	.Ltmp3602-.Ltmp3601             # Record length
.Ltmp3601:
	.short	4414                            # Record kind: S_LOCAL
	.long	33                              # TypeIndex
	.short	0                               # Flags
	.asciz	"v"
	.p2align	2, 0x0
.Ltmp3602:
	.cv_def_range	 .Ltmp2228 .Ltmp2231, reg, 353
	.short	2                               # Record length
	.short	4430                            # Record kind: S_INLINESITE_END
	.short	2                               # Record length
	.short	4431                            # Record kind: S_PROC_ID_END
.Ltmp3328:
	.p2align	2, 0x0
	.cv_linetable	65, dec_block16, .Lfunc_end5
	.long	241                             # Symbol subsection for globals
	.long	.Ltmp3604-.Ltmp3603             # Subsection size
.Ltmp3603:
	.short	.Ltmp3606-.Ltmp3605             # Record length
.Ltmp3605:
	.short	4364                            # Record kind: S_LDATA32
	.long	116                             # Type
	.secrel32	W                       # DataOffset
	.secidx	W                               # Segment
	.asciz	"W"                             # Name
	.p2align	2, 0x0
.Ltmp3606:
	.short	.Ltmp3608-.Ltmp3607             # Record length
.Ltmp3607:
	.short	4364                            # Record kind: S_LDATA32
	.long	35                              # Type
	.secrel32	N                       # DataOffset
	.secidx	N                               # Segment
	.asciz	"N"                             # Name
	.p2align	2, 0x0
.Ltmp3608:
	.short	.Ltmp3610-.Ltmp3609             # Record length
.Ltmp3609:
	.short	4364                            # Record kind: S_LDATA32
	.long	35                              # Type
	.secrel32	B                       # DataOffset
	.secidx	B                               # Segment
	.asciz	"B"                             # Name
	.p2align	2, 0x0
.Ltmp3610:
	.short	.Ltmp3612-.Ltmp3611             # Record length
.Ltmp3611:
	.short	4364                            # Record kind: S_LDATA32
	.long	35                              # Type
	.secrel32	nblocks                 # DataOffset
	.secidx	nblocks                         # Segment
	.asciz	"nblocks"                       # Name
	.p2align	2, 0x0
.Ltmp3612:
	.short	.Ltmp3614-.Ltmp3613             # Record length
.Ltmp3613:
	.short	4364                            # Record kind: S_LDATA32
	.long	4103                            # Type
	.secrel32	Tg                      # DataOffset
	.secidx	Tg                              # Segment
	.asciz	"Tg"                            # Name
	.p2align	2, 0x0
.Ltmp3614:
	.short	.Ltmp3616-.Ltmp3615             # Record length
.Ltmp3615:
	.short	4364                            # Record kind: S_LDATA32
	.long	4103                            # Type
	.secrel32	Rf                      # DataOffset
	.secidx	Rf                              # Segment
	.asciz	"Rf"                            # Name
	.p2align	2, 0x0
.Ltmp3616:
	.short	.Ltmp3618-.Ltmp3617             # Record length
.Ltmp3617:
	.short	4364                            # Record kind: S_LDATA32
	.long	4103                            # Type
	.secrel32	Sd                      # DataOffset
	.secidx	Sd                              # Segment
	.asciz	"Sd"                            # Name
	.p2align	2, 0x0
.Ltmp3618:
	.short	.Ltmp3620-.Ltmp3619             # Record length
.Ltmp3619:
	.short	4364                            # Record kind: S_LDATA32
	.long	1568                            # Type
	.secrel32	Back                    # DataOffset
	.secidx	Back                            # Segment
	.asciz	"Back"                          # Name
	.p2align	2, 0x0
.Ltmp3620:
	.short	.Ltmp3622-.Ltmp3621             # Record length
.Ltmp3621:
	.short	4364                            # Record kind: S_LDATA32
	.long	4237                            # Type
	.secrel32	blk                     # DataOffset
	.secidx	blk                             # Segment
	.asciz	"blk"                           # Name
	.p2align	2, 0x0
.Ltmp3622:
	.short	.Ltmp3624-.Ltmp3623             # Record length
.Ltmp3623:
	.short	4364                            # Record kind: S_LDATA32
	.long	1571                            # Type
	.secrel32	blen_                   # DataOffset
	.secidx	blen_                           # Segment
	.asciz	"blen_"                         # Name
	.p2align	2, 0x0
.Ltmp3624:
	.short	.Ltmp3626-.Ltmp3625             # Record length
.Ltmp3625:
	.short	4364                            # Record kind: S_LDATA32
	.long	1571                            # Type
	.secrel32	boff                    # DataOffset
	.secidx	boff                            # Segment
	.asciz	"boff"                          # Name
	.p2align	2, 0x0
.Ltmp3626:
	.short	.Ltmp3628-.Ltmp3627             # Record length
.Ltmp3627:
	.short	4364                            # Record kind: S_LDATA32
	.long	4103                            # Type
	.secrel32	instream                # DataOffset
	.secidx	instream                        # Segment
	.asciz	"instream"                      # Name
	.p2align	2, 0x0
.Ltmp3628:
	.short	.Ltmp3630-.Ltmp3629             # Record length
.Ltmp3629:
	.short	4364                            # Record kind: S_LDATA32
	.long	4238                            # Type
	.secrel32	nextjob                 # DataOffset
	.secidx	nextjob                         # Segment
	.asciz	"nextjob"                       # Name
	.p2align	2, 0x0
.Ltmp3630:
.Ltmp3604:
	.p2align	2, 0x0
	.long	241
	.long	.Ltmp3632-.Ltmp3631             # Subsection size
.Ltmp3631:
	.short	.Ltmp3634-.Ltmp3633             # Record length
.Ltmp3633:
	.short	4360                            # Record kind: S_UDT
	.long	35                              # Type
	.asciz	"uint64_t"
	.p2align	2, 0x0
.Ltmp3634:
	.short	.Ltmp3636-.Ltmp3635             # Record length
.Ltmp3635:
	.short	4360                            # Record kind: S_UDT
	.long	32                              # Type
	.asciz	"uint8_t"
	.p2align	2, 0x0
.Ltmp3636:
	.short	.Ltmp3638-.Ltmp3637             # Record length
.Ltmp3637:
	.short	4360                            # Record kind: S_UDT
	.long	35                              # Type
	.asciz	"size_t"
	.p2align	2, 0x0
.Ltmp3638:
	.short	.Ltmp3640-.Ltmp3639             # Record length
.Ltmp3639:
	.short	4360                            # Record kind: S_UDT
	.long	4127                            # Type
	.asciz	"Scratch"
	.p2align	2, 0x0
.Ltmp3640:
	.short	.Ltmp3642-.Ltmp3641             # Record length
.Ltmp3641:
	.short	4360                            # Record kind: S_UDT
	.long	117                             # Type
	.asciz	"uint32_t"
	.p2align	2, 0x0
.Ltmp3642:
	.short	.Ltmp3644-.Ltmp3643             # Record length
.Ltmp3643:
	.short	4360                            # Record kind: S_UDT
	.long	4131                            # Type
	.asciz	"Enc"
	.p2align	2, 0x0
.Ltmp3644:
	.short	.Ltmp3646-.Ltmp3645             # Record length
.Ltmp3645:
	.short	4360                            # Record kind: S_UDT
	.long	4135                            # Type
	.asciz	"Dec"
	.p2align	2, 0x0
.Ltmp3646:
	.short	.Ltmp3648-.Ltmp3647             # Record length
.Ltmp3647:
	.short	4360                            # Record kind: S_UDT
	.long	33                              # Type
	.asciz	"uint16_t"
	.p2align	2, 0x0
.Ltmp3648:
	.short	.Ltmp3650-.Ltmp3649             # Record length
.Ltmp3649:
	.short	4360                            # Record kind: S_UDT
	.long	4127                            # Type
	.asciz	"Scratch"
	.p2align	2, 0x0
.Ltmp3650:
	.short	.Ltmp3652-.Ltmp3651             # Record length
.Ltmp3651:
	.short	4360                            # Record kind: S_UDT
	.long	4131                            # Type
	.asciz	"Enc"
	.p2align	2, 0x0
.Ltmp3652:
	.short	.Ltmp3654-.Ltmp3653             # Record length
.Ltmp3653:
	.short	4360                            # Record kind: S_UDT
	.long	4135                            # Type
	.asciz	"Dec"
	.p2align	2, 0x0
.Ltmp3654:
	.short	.Ltmp3656-.Ltmp3655             # Record length
.Ltmp3655:
	.short	4360                            # Record kind: S_UDT
	.long	19                              # Type
	.asciz	"int64_t"
	.p2align	2, 0x0
.Ltmp3656:
	.short	.Ltmp3658-.Ltmp3657             # Record length
.Ltmp3657:
	.short	4360                            # Record kind: S_UDT
	.long	4202                            # Type
	.asciz	"FILE"
	.p2align	2, 0x0
.Ltmp3658:
	.short	.Ltmp3660-.Ltmp3659             # Record length
.Ltmp3659:
	.short	4360                            # Record kind: S_UDT
	.long	4202                            # Type
	.asciz	"_iobuf"
	.p2align	2, 0x0
.Ltmp3660:
	.short	.Ltmp3662-.Ltmp3661             # Record length
.Ltmp3661:
	.short	4360                            # Record kind: S_UDT
	.long	4211                            # Type
	.asciz	"LARGE_INTEGER"
	.p2align	2, 0x0
.Ltmp3662:
	.short	.Ltmp3664-.Ltmp3663             # Record length
.Ltmp3663:
	.short	4360                            # Record kind: S_UDT
	.long	34                              # Type
	.asciz	"DWORD"
	.p2align	2, 0x0
.Ltmp3664:
	.short	.Ltmp3666-.Ltmp3665             # Record length
.Ltmp3665:
	.short	4360                            # Record kind: S_UDT
	.long	18                              # Type
	.asciz	"LONG"
	.p2align	2, 0x0
.Ltmp3666:
	.short	.Ltmp3668-.Ltmp3667             # Record length
.Ltmp3667:
	.short	4360                            # Record kind: S_UDT
	.long	19                              # Type
	.asciz	"LONGLONG"
	.p2align	2, 0x0
.Ltmp3668:
	.short	.Ltmp3670-.Ltmp3669             # Record length
.Ltmp3669:
	.short	4360                            # Record kind: S_UDT
	.long	4211                            # Type
	.asciz	"_LARGE_INTEGER"
	.p2align	2, 0x0
.Ltmp3670:
	.short	.Ltmp3672-.Ltmp3671             # Record length
.Ltmp3671:
	.short	4360                            # Record kind: S_UDT
	.long	116                             # Type
	.asciz	"int32_t"
	.p2align	2, 0x0
.Ltmp3672:
	.short	.Ltmp3674-.Ltmp3673             # Record length
.Ltmp3673:
	.short	4360                            # Record kind: S_UDT
	.long	17                              # Type
	.asciz	"int16_t"
	.p2align	2, 0x0
.Ltmp3674:
.Ltmp3632:
	.p2align	2, 0x0
	.cv_filechecksums                       # File index to string table offset subsection
	.cv_stringtable                         # String table
	.long	241
	.long	.Ltmp3676-.Ltmp3675             # Subsection size
.Ltmp3675:
	.short	.Ltmp3678-.Ltmp3677             # Record length
.Ltmp3677:
	.short	4428                            # Record kind: S_BUILDINFO
	.long	4245                            # LF_BUILDINFO index
	.p2align	2, 0x0
.Ltmp3678:
.Ltmp3676:
	.p2align	2, 0x0
	.section	.debug$T,"dr"
	.p2align	2, 0x0
	.long	4                               # Debug section magic
	# ArgList (0x1000)
	.short	0x6                             # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x0                             # NumArgs
	# Procedure (0x1001)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x41                            # ReturnType: double
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x0                             # NumParameters
	.long	0x1000                          # ArgListType: ()
	# FuncId (0x1002)
	.short	0xe                             # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1001                          # FunctionType: double ()
	.asciz	"now"                           # Name
	# ArgList (0x1003)
	.short	0xa                             # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x1                             # NumArgs
	.long	0x74                            # Argument: int
	# Procedure (0x1004)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x3                             # ReturnType: void
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x1                             # NumParameters
	.long	0x1003                          # ArgListType: (int)
	# FuncId (0x1005)
	.short	0xe                             # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1004                          # FunctionType: void (int)
	.asciz	"run"                           # Name
	# Modifier (0x1006)
	.short	0xa                             # Record length
	.short	0x1001                          # Record kind: LF_MODIFIER
	.long	0x20                            # ModifiedType: unsigned char
	.short	0x1                             # Modifiers ( Const (0x1) )
	.byte	242
	.byte	241
	# Pointer (0x1007)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x1006                          # PointeeType: const unsigned char
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# ArgList (0x1008)
	.short	0xe                             # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x2                             # NumArgs
	.long	0x1007                          # Argument: const unsigned char*
	.long	0x23                            # Argument: unsigned __int64
	# Procedure (0x1009)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x23                            # ReturnType: unsigned __int64
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x2                             # NumParameters
	.long	0x1008                          # ArgListType: (const unsigned char*, unsigned __int64)
	# FuncId (0x100A)
	.short	0xe                             # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1009                          # FunctionType: unsigned __int64 (const unsigned char*, unsigned __int64)
	.asciz	"fnv"                           # Name
	# ArgList (0x100B)
	.short	0xa                             # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x1                             # NumArgs
	.long	0x603                           # Argument: void*
	# Procedure (0x100C)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x603                           # ReturnType: void*
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x1                             # NumParameters
	.long	0x100b                          # ArgListType: (void*)
	# FuncId (0x100D)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x100c                          # FunctionType: void* (void*)
	.asciz	"work"                          # Name
	.byte	243
	.byte	242
	.byte	241
	# Struct (0x100E)
	.short	0x1e                            # Record length
	.short	0x1505                          # Record kind: LF_STRUCTURE
	.short	0x0                             # MemberCount
	.short	0x80                            # Properties ( ForwardReference (0x80) )
	.long	0x0                             # FieldList
	.long	0x0                             # DerivedFrom
	.long	0x0                             # VShape
	.short	0x0                             # SizeOf
	.asciz	"Scratch"                       # Name
	.byte	242
	.byte	241
	# Pointer (0x100F)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x100e                          # PointeeType: Scratch
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# ArgList (0x1010)
	.short	0x16                            # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x4                             # NumArgs
	.long	0x100f                          # Argument: Scratch*
	.long	0x23                            # Argument: unsigned __int64
	.long	0x23                            # Argument: unsigned __int64
	.long	0x620                           # Argument: unsigned char*
	# Procedure (0x1011)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x23                            # ReturnType: unsigned __int64
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x4                             # NumParameters
	.long	0x1010                          # ArgListType: (Scratch*, unsigned __int64, unsigned __int64, unsigned char*)
	# Array (0x1012)
	.short	0xe                             # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x75                            # ElementType: unsigned
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x100                           # SizeOf
	.byte	0                               # Name
	.byte	241
	# Array (0x1013)
	.short	0x12                            # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x1012                          # ElementType
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x8004
	.long	0x10000                         # SizeOf
	.byte	0                               # Name
	.byte	241
	# Array (0x1014)
	.short	0x12                            # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x1013                          # ElementType
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x8004
	.long	0x40000                         # SizeOf
	.byte	0                               # Name
	.byte	241
	# Array (0x1015)
	.short	0xe                             # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x75                            # ElementType: unsigned
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x400                           # SizeOf
	.byte	0                               # Name
	.byte	241
	# Array (0x1016)
	.short	0x12                            # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x1015                          # ElementType
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x8004
	.long	0x10000                         # SizeOf
	.byte	0                               # Name
	.byte	241
	# Array (0x1017)
	.short	0x12                            # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x1016                          # ElementType
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x8004
	.long	0x40000                         # SizeOf
	.byte	0                               # Name
	.byte	241
	# Array (0x1018)
	.short	0xe                             # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x1012                          # ElementType
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x2000                          # SizeOf
	.byte	0                               # Name
	.byte	241
	# Struct (0x1019)
	.short	0x1a                            # Record length
	.short	0x1505                          # Record kind: LF_STRUCTURE
	.short	0x0                             # MemberCount
	.short	0x80                            # Properties ( ForwardReference (0x80) )
	.long	0x0                             # FieldList
	.long	0x0                             # DerivedFrom
	.long	0x0                             # VShape
	.short	0x0                             # SizeOf
	.asciz	"Enc"                           # Name
	.byte	242
	.byte	241
	# Array (0x101A)
	.short	0xe                             # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x1019                          # ElementType: Enc
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x1000                          # SizeOf
	.byte	0                               # Name
	.byte	241
	# Array (0x101B)
	.short	0x12                            # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x101a                          # ElementType
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x8004
	.long	0x100000                        # SizeOf
	.byte	0                               # Name
	.byte	241
	# Struct (0x101C)
	.short	0x1a                            # Record length
	.short	0x1505                          # Record kind: LF_STRUCTURE
	.short	0x0                             # MemberCount
	.short	0x80                            # Properties ( ForwardReference (0x80) )
	.long	0x0                             # FieldList
	.long	0x0                             # DerivedFrom
	.long	0x0                             # VShape
	.short	0x0                             # SizeOf
	.asciz	"Dec"                           # Name
	.byte	242
	.byte	241
	# Array (0x101D)
	.short	0x12                            # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x101c                          # ElementType: Dec
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x8004
	.long	0xc0000                         # SizeOf
	.byte	0                               # Name
	.byte	241
	# FieldList (0x101E)
	.short	0xee                            # Record length
	.short	0x1203                          # Record kind: LF_FIELDLIST
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x1014                          # Type
	.short	0x0                             # FieldOffset
	.asciz	"hd"                            # Name
	.byte	243
	.byte	242
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x1017                          # Type
	.short	0x8004
	.long	0x40000                         # FieldOffset
	.asciz	"hs"                            # Name
	.byte	243
	.byte	242
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x1018                          # Type
	.short	0x8004
	.long	0x80000                         # FieldOffset
	.asciz	"hm"                            # Name
	.byte	243
	.byte	242
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x101b                          # Type
	.short	0x8004
	.long	0x82000                         # FieldOffset
	.asciz	"enc"                           # Name
	.byte	242
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x101d                          # Type
	.short	0x8004
	.long	0x182000                        # FieldOffset
	.asciz	"dec"                           # Name
	.byte	242
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x620                           # Type: unsigned char*
	.short	0x8004
	.long	0x242000                        # FieldOffset
	.asciz	"sym"                           # Name
	.byte	242
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x620                           # Type: unsigned char*
	.short	0x8004
	.long	0x242008                        # FieldOffset
	.asciz	"cx"                            # Name
	.byte	243
	.byte	242
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x620                           # Type: unsigned char*
	.short	0x8004
	.long	0x242010                        # FieldOffset
	.asciz	"tmp"                           # Name
	.byte	242
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x621                           # Type: unsigned short*
	.short	0x8004
	.long	0x242018                        # FieldOffset
	.asciz	"words"                         # Name
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x23                            # Type: unsigned __int64
	.short	0x8004
	.long	0x242020                        # FieldOffset
	.asciz	"wcap"                          # Name
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x621                           # Type: unsigned short*
	.short	0x8004
	.long	0x242028                        # FieldOffset
	.asciz	"n16t"                          # Name
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x621                           # Type: unsigned short*
	.short	0x8004
	.long	0x242030                        # FieldOffset
	.asciz	"n16r"                          # Name
	.byte	241
	# Struct (0x101F)
	.short	0x22                            # Record length
	.short	0x1505                          # Record kind: LF_STRUCTURE
	.short	0xc                             # MemberCount
	.short	0x0                             # Properties
	.long	0x101e                          # FieldList: <field list>
	.long	0x0                             # DerivedFrom
	.long	0x0                             # VShape
	.short	0x8004
	.long	0x242038                        # SizeOf
	.asciz	"Scratch"                       # Name
	.byte	242
	.byte	241
	# StringId (0x1020)
	.short	0x32                            # Record length
	.short	0x1605                          # Record kind: LF_STRING_ID
	.long	0x0                             # Id
	.asciz	"C:\\tmp\\industry\\checkpoints\\src\\fd4clean.c" # StringData
	.byte	241
	# UdtSourceLine (0x1021)
	.short	0xe                             # Record length
	.short	0x1606                          # Record kind: LF_UDT_SRC_LINE
	.long	0x101f                          # UDT: Scratch
	.long	0x1020                          # SourceFile: C:\tmp\industry\checkpoints\src\fd4clean.c
	.long	0x25                            # LineNumber
	# FieldList (0x1022)
	.short	0x52                            # Record length
	.short	0x1203                          # Record kind: LF_FIELDLIST
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x75                            # Type: unsigned
	.short	0x0                             # FieldOffset
	.asciz	"xmax"                          # Name
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x75                            # Type: unsigned
	.short	0x4                             # FieldOffset
	.asciz	"rcp"                           # Name
	.byte	242
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x75                            # Type: unsigned
	.short	0x8                             # FieldOffset
	.asciz	"bias"                          # Name
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x21                            # Type: unsigned short
	.short	0xc                             # FieldOffset
	.asciz	"cmpl"                          # Name
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x21                            # Type: unsigned short
	.short	0xe                             # FieldOffset
	.asciz	"shift"                         # Name
	# Struct (0x1023)
	.short	0x1a                            # Record length
	.short	0x1505                          # Record kind: LF_STRUCTURE
	.short	0x5                             # MemberCount
	.short	0x0                             # Properties
	.long	0x1022                          # FieldList: <field list>
	.long	0x0                             # DerivedFrom
	.long	0x0                             # VShape
	.short	0x10                            # SizeOf
	.asciz	"Enc"                           # Name
	.byte	242
	.byte	241
	# UdtSourceLine (0x1024)
	.short	0xe                             # Record length
	.short	0x1606                          # Record kind: LF_UDT_SRC_LINE
	.long	0x1023                          # UDT: Enc
	.long	0x1020                          # SourceFile: C:\tmp\industry\checkpoints\src\fd4clean.c
	.long	0x22                            # LineNumber
	# Array (0x1025)
	.short	0xe                             # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x20                            # ElementType: unsigned char
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x800                           # SizeOf
	.byte	0                               # Name
	.byte	241
	# FieldList (0x1026)
	.short	0x22                            # Record length
	.short	0x1203                          # Record kind: LF_FIELDLIST
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x1015                          # Type
	.short	0x0                             # FieldOffset
	.asciz	"fc"                            # Name
	.byte	243
	.byte	242
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x1025                          # Type
	.short	0x400                           # FieldOffset
	.asciz	"slot"                          # Name
	.byte	241
	# Struct (0x1027)
	.short	0x1a                            # Record length
	.short	0x1505                          # Record kind: LF_STRUCTURE
	.short	0x2                             # MemberCount
	.short	0x0                             # Properties
	.long	0x1026                          # FieldList: <field list>
	.long	0x0                             # DerivedFrom
	.long	0x0                             # VShape
	.short	0xc00                           # SizeOf
	.asciz	"Dec"                           # Name
	.byte	242
	.byte	241
	# UdtSourceLine (0x1028)
	.short	0xe                             # Record length
	.short	0x1606                          # Record kind: LF_UDT_SRC_LINE
	.long	0x1027                          # UDT: Dec
	.long	0x1020                          # SourceFile: C:\tmp\industry\checkpoints\src\fd4clean.c
	.long	0x24                            # LineNumber
	# FuncId (0x1029)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1011                          # FunctionType: unsigned __int64 (Scratch*, unsigned __int64, unsigned __int64, unsigned char*)
	.asciz	"enc_job"                       # Name
	# ArgList (0x102A)
	.short	0x16                            # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x4                             # NumArgs
	.long	0x100f                          # Argument: Scratch*
	.long	0x1007                          # Argument: const unsigned char*
	.long	0x23                            # Argument: unsigned __int64
	.long	0x23                            # Argument: unsigned __int64
	# Procedure (0x102B)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x3                             # ReturnType: void
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x4                             # NumParameters
	.long	0x102a                          # ArgListType: (Scratch*, const unsigned char*, unsigned __int64, unsigned __int64)
	# FuncId (0x102C)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x102b                          # FunctionType: void (Scratch*, const unsigned char*, unsigned __int64, unsigned __int64)
	.asciz	"dec_job"                       # Name
	# Pointer (0x102D)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x20                            # PointeeType: unsigned char
	.long	0x1100c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8, isRestricted ]
	# ArgList (0x102E)
	.short	0x1e                            # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x6                             # NumArgs
	.long	0x100f                          # Argument: Scratch*
	.long	0x1007                          # Argument: const unsigned char*
	.long	0x1007                          # Argument: const unsigned char*
	.long	0x1007                          # Argument: const unsigned char*
	.long	0x102d                          # Argument: unsigned char* __restrict
	.long	0x23                            # Argument: unsigned __int64
	# Procedure (0x102F)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x3                             # ReturnType: void
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x6                             # NumParameters
	.long	0x102e                          # ArgListType: (Scratch*, const unsigned char*, const unsigned char*, const unsigned char*, unsigned char* __restrict, unsigned __int64)
	# FuncId (0x1030)
	.short	0x16                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x102f                          # FunctionType: void (Scratch*, const unsigned char*, const unsigned char*, const unsigned char*, unsigned char* __restrict, unsigned __int64)
	.asciz	"dec_block32"                   # Name
	# ArgList (0x1031)
	.short	0xe                             # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x2                             # NumArgs
	.long	0x75                            # Argument: unsigned
	.long	0x621                           # Argument: unsigned short*
	# Procedure (0x1032)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x74                            # ReturnType: int
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x2                             # NumParameters
	.long	0x1031                          # ArgListType: (unsigned, unsigned short*)
	# FuncId (0x1033)
	.short	0x16                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1032                          # FunctionType: int (unsigned, unsigned short*)
	.asciz	"f32_to_f16"                    # Name
	.byte	241
	# ArgList (0x1034)
	.short	0xa                             # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x1                             # NumArgs
	.long	0x21                            # Argument: unsigned short
	# Procedure (0x1035)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x75                            # ReturnType: unsigned
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x1                             # NumParameters
	.long	0x1034                          # ArgListType: (unsigned short)
	# FuncId (0x1036)
	.short	0x16                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1035                          # FunctionType: unsigned (unsigned short)
	.asciz	"f16_to_f32"                    # Name
	.byte	241
	# ArgList (0x1037)
	.short	0x1e                            # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x6                             # NumArgs
	.long	0x100f                          # Argument: Scratch*
	.long	0x1007                          # Argument: const unsigned char*
	.long	0x1007                          # Argument: const unsigned char*
	.long	0x1007                          # Argument: const unsigned char*
	.long	0x23                            # Argument: unsigned __int64
	.long	0x620                           # Argument: unsigned char*
	# Procedure (0x1038)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x23                            # ReturnType: unsigned __int64
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x6                             # NumParameters
	.long	0x1037                          # ArgListType: (Scratch*, const unsigned char*, const unsigned char*, const unsigned char*, unsigned __int64, unsigned char*)
	# FuncId (0x1039)
	.short	0x16                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1038                          # FunctionType: unsigned __int64 (Scratch*, const unsigned char*, const unsigned char*, const unsigned char*, unsigned __int64, unsigned char*)
	.asciz	"enc_block32"                   # Name
	# Procedure (0x103A)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x75                            # ReturnType: unsigned
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x2                             # NumParameters
	.long	0x1008                          # ArgListType: (const unsigned char*, unsigned __int64)
	# FuncId (0x103B)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x103a                          # FunctionType: unsigned (const unsigned char*, unsigned __int64)
	.asciz	"rd32"                          # Name
	.byte	243
	.byte	242
	.byte	241
	# ArgList (0x103C)
	.short	0xa                             # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x1                             # NumArgs
	.long	0x75                            # Argument: unsigned
	# Procedure (0x103D)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x13                            # ReturnType: __int64
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x1                             # NumParameters
	.long	0x103c                          # ArgListType: (unsigned)
	# FuncId (0x103E)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x103d                          # FunctionType: __int64 (unsigned)
	.asciz	"ordv32"                        # Name
	.byte	241
	# Modifier (0x103F)
	.short	0xa                             # Record length
	.short	0x1001                          # Record kind: LF_MODIFIER
	.long	0x75                            # ModifiedType: unsigned
	.short	0x1                             # Modifiers ( Const (0x1) )
	.byte	242
	.byte	241
	# Pointer (0x1040)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x103f                          # PointeeType: const unsigned
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# ArgList (0x1041)
	.short	0xe                             # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x2                             # NumArgs
	.long	0x1040                          # Argument: const unsigned*
	.long	0x74                            # Argument: int
	# Procedure (0x1042)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x23                            # ReturnType: unsigned __int64
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x2                             # NumParameters
	.long	0x1041                          # ArgListType: (const unsigned*, int)
	# FuncId (0x1043)
	.short	0x16                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1042                          # FunctionType: unsigned __int64 (const unsigned*, int)
	.asciz	"cost_row"                      # Name
	.byte	243
	.byte	242
	.byte	241
	# Pointer (0x1044)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x1007                          # PointeeType: const unsigned char*
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# Modifier (0x1045)
	.short	0xa                             # Record length
	.short	0x1001                          # Record kind: LF_MODIFIER
	.long	0x101c                          # ModifiedType: Dec
	.short	0x1                             # Modifiers ( Const (0x1) )
	.byte	242
	.byte	241
	# Pointer (0x1046)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x1045                          # PointeeType: const Dec
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# ArgList (0x1047)
	.short	0x16                            # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x4                             # NumArgs
	.long	0x75                            # Argument: unsigned
	.long	0x1044                          # Argument: const unsigned char**
	.long	0x1046                          # Argument: const Dec*
	.long	0x620                           # Argument: unsigned char*
	# Procedure (0x1048)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x75                            # ReturnType: unsigned
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x4                             # NumParameters
	.long	0x1047                          # ArgListType: (unsigned, const unsigned char**, const Dec*, unsigned char*)
	# FuncId (0x1049)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1048                          # FunctionType: unsigned (unsigned, const unsigned char**, const Dec*, unsigned char*)
	.asciz	"get16"                         # Name
	.byte	242
	.byte	241
	# ArgList (0x104A)
	.short	0xa                             # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x1                             # NumArgs
	.long	0x13                            # Argument: __int64
	# Procedure (0x104B)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x75                            # ReturnType: unsigned
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x1                             # NumParameters
	.long	0x104a                          # ArgListType: (__int64)
	# FuncId (0x104C)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x104b                          # FunctionType: unsigned (__int64)
	.asciz	"unord32"                       # Name
	# ArgList (0x104D)
	.short	0x12                            # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x3                             # NumArgs
	.long	0x620                           # Argument: unsigned char*
	.long	0x23                            # Argument: unsigned __int64
	.long	0x75                            # Argument: unsigned
	# Procedure (0x104E)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x3                             # ReturnType: void
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x3                             # NumParameters
	.long	0x104d                          # ArgListType: (unsigned char*, unsigned __int64, unsigned)
	# FuncId (0x104F)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x104e                          # FunctionType: void (unsigned char*, unsigned __int64, unsigned)
	.asciz	"wr32"                          # Name
	.byte	243
	.byte	242
	.byte	241
	# ArgList (0x1050)
	.short	0x12                            # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x3                             # NumArgs
	.long	0x1040                          # Argument: const unsigned*
	.long	0x74                            # Argument: int
	.long	0x621                           # Argument: unsigned short*
	# Procedure (0x1051)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x74                            # ReturnType: int
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x3                             # NumParameters
	.long	0x1050                          # ArgListType: (const unsigned*, int, unsigned short*)
	# FuncId (0x1052)
	.short	0x16                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1051                          # FunctionType: int (const unsigned*, int, unsigned short*)
	.asciz	"normalise"                     # Name
	.byte	242
	.byte	241
	# Modifier (0x1053)
	.short	0xa                             # Record length
	.short	0x1001                          # Record kind: LF_MODIFIER
	.long	0x21                            # ModifiedType: unsigned short
	.short	0x1                             # Modifiers ( Const (0x1) )
	.byte	242
	.byte	241
	# Pointer (0x1054)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x1053                          # PointeeType: const unsigned short
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# ArgList (0x1055)
	.short	0x16                            # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x4                             # NumArgs
	.long	0x100f                          # Argument: Scratch*
	.long	0x74                            # Argument: int
	.long	0x1054                          # Argument: const unsigned short*
	.long	0x74                            # Argument: int
	# Procedure (0x1056)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x3                             # ReturnType: void
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x4                             # NumParameters
	.long	0x1055                          # ArgListType: (Scratch*, int, const unsigned short*, int)
	# FuncId (0x1057)
	.short	0x16                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1056                          # FunctionType: void (Scratch*, int, const unsigned short*, int)
	.asciz	"build_enc"                     # Name
	.byte	242
	.byte	241
	# Pointer (0x1058)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x21                            # PointeeType: unsigned short
	.long	0x1100c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8, isRestricted ]
	# Pointer (0x1059)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x1058                          # PointeeType: unsigned short* __restrict
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# Modifier (0x105A)
	.short	0xa                             # Record length
	.short	0x1001                          # Record kind: LF_MODIFIER
	.long	0x1019                          # ModifiedType: Enc
	.short	0x1                             # Modifiers ( Const (0x1) )
	.byte	242
	.byte	241
	# Pointer (0x105B)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x105a                          # PointeeType: const Enc
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# ArgList (0x105C)
	.short	0x12                            # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x3                             # NumArgs
	.long	0x75                            # Argument: unsigned
	.long	0x1059                          # Argument: unsigned short* __restrict*
	.long	0x105b                          # Argument: const Enc*
	# Procedure (0x105D)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x75                            # ReturnType: unsigned
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x3                             # NumParameters
	.long	0x105c                          # ArgListType: (unsigned, unsigned short* __restrict*, const Enc*)
	# FuncId (0x105E)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x105d                          # FunctionType: unsigned (unsigned, unsigned short* __restrict*, const Enc*)
	.asciz	"put16"                         # Name
	.byte	242
	.byte	241
	# FuncId (0x105F)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x103a                          # FunctionType: unsigned (const unsigned char*, unsigned __int64)
	.asciz	"rd16"                          # Name
	.byte	243
	.byte	242
	.byte	241
	# FuncId (0x1060)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x103d                          # FunctionType: __int64 (unsigned)
	.asciz	"ordv16"                        # Name
	.byte	241
	# FuncId (0x1061)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x104b                          # FunctionType: unsigned (__int64)
	.asciz	"unord16"                       # Name
	# FuncId (0x1062)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x104e                          # FunctionType: void (unsigned char*, unsigned __int64, unsigned)
	.asciz	"wr16"                          # Name
	.byte	243
	.byte	242
	.byte	241
	# Pointer (0x1063)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x670                           # PointeeType: char*
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# ArgList (0x1064)
	.short	0xe                             # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x2                             # NumArgs
	.long	0x74                            # Argument: int
	.long	0x1063                          # Argument: char**
	# Procedure (0x1065)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x74                            # ReturnType: int
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x2                             # NumParameters
	.long	0x1064                          # ArgListType: (int, char**)
	# FuncId (0x1066)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1065                          # FunctionType: int (int, char**)
	.asciz	"main"                          # Name
	.byte	243
	.byte	242
	.byte	241
	# Struct (0x1067)
	.short	0x1e                            # Record length
	.short	0x1505                          # Record kind: LF_STRUCTURE
	.short	0x0                             # MemberCount
	.short	0x80                            # Properties ( ForwardReference (0x80) )
	.long	0x0                             # FieldList
	.long	0x0                             # DerivedFrom
	.long	0x0                             # VShape
	.short	0x0                             # SizeOf
	.asciz	"_iobuf"                        # Name
	.byte	243
	.byte	242
	.byte	241
	# Pointer (0x1068)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x1067                          # PointeeType: _iobuf
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# FieldList (0x1069)
	.short	0x1a                            # Record length
	.short	0x1203                          # Record kind: LF_FIELDLIST
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x603                           # Type: void*
	.short	0x0                             # FieldOffset
	.asciz	"_Placeholder"                  # Name
	.byte	241
	# Struct (0x106A)
	.short	0x1e                            # Record length
	.short	0x1505                          # Record kind: LF_STRUCTURE
	.short	0x1                             # MemberCount
	.short	0x0                             # Properties
	.long	0x1069                          # FieldList: <field list>
	.long	0x0                             # DerivedFrom
	.long	0x0                             # VShape
	.short	0x8                             # SizeOf
	.asciz	"_iobuf"                        # Name
	.byte	243
	.byte	242
	.byte	241
	# StringId (0x106B)
	.short	0x86                            # Record length
	.short	0x1605                          # Record kind: LF_STRING_ID
	.long	0x0                             # Id
	.asciz	"C:\\Users\\Sofi Budman\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\ziglang\\lib\\libc\\include\\any-windows-any\\stdio.h" # StringData
	# UdtSourceLine (0x106C)
	.short	0xe                             # Record length
	.short	0x1606                          # Record kind: LF_UDT_SRC_LINE
	.long	0x106a                          # UDT: _iobuf
	.long	0x106b                          # SourceFile: C:\Users\Sofi Budman\AppData\Local\Programs\Python\Python312\Lib\site-packages\ziglang\lib\libc\include\any-windows-any\stdio.h
	.long	0x21                            # LineNumber
	# Union (0x106D)
	.short	0x1e                            # Record length
	.short	0x1506                          # Record kind: LF_UNION
	.short	0x0                             # MemberCount
	.short	0x80                            # Properties ( ForwardReference (0x80) )
	.long	0x0                             # FieldList
	.short	0x0                             # SizeOf
	.asciz	"_LARGE_INTEGER"                # Name
	.byte	243
	.byte	242
	.byte	241
	# FieldList (0x106E)
	.short	0x2a                            # Record length
	.short	0x1203                          # Record kind: LF_FIELDLIST
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x22                            # Type: unsigned long
	.short	0x0                             # FieldOffset
	.asciz	"LowPart"                       # Name
	.byte	242
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x12                            # Type: long
	.short	0x4                             # FieldOffset
	.asciz	"HighPart"                      # Name
	.byte	241
	# Struct (0x106F)
	.short	0x32                            # Record length
	.short	0x1505                          # Record kind: LF_STRUCTURE
	.short	0x2                             # MemberCount
	.short	0x8                             # Properties ( Nested (0x8) )
	.long	0x106e                          # FieldList: <field list>
	.long	0x0                             # DerivedFrom
	.long	0x0                             # VShape
	.short	0x8                             # SizeOf
	.asciz	"_LARGE_INTEGER::<unnamed-tag>" # Name
	# StringId (0x1070)
	.short	0x86                            # Record length
	.short	0x1605                          # Record kind: LF_STRING_ID
	.long	0x0                             # Id
	.asciz	"C:\\Users\\Sofi Budman\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\ziglang\\lib\\libc\\include\\any-windows-any\\winnt.h" # StringData
	# UdtSourceLine (0x1071)
	.short	0xe                             # Record length
	.short	0x1606                          # Record kind: LF_UDT_SRC_LINE
	.long	0x106f                          # UDT: _LARGE_INTEGER::<unnamed-tag>
	.long	0x1070                          # SourceFile: C:\Users\Sofi Budman\AppData\Local\Programs\Python\Python312\Lib\site-packages\ziglang\lib\libc\include\any-windows-any\winnt.h
	.long	0x21b                           # LineNumber
	# FieldList (0x1072)
	.short	0x56                            # Record length
	.short	0x1203                          # Record kind: LF_FIELDLIST
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x22                            # Type: unsigned long
	.short	0x0                             # FieldOffset
	.asciz	"LowPart"                       # Name
	.byte	242
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x12                            # Type: long
	.short	0x4                             # FieldOffset
	.asciz	"HighPart"                      # Name
	.byte	241
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x106f                          # Type: _LARGE_INTEGER::<unnamed-tag>
	.short	0x0                             # FieldOffset
	.asciz	"u"                             # Name
	.short	0x150d                          # Member kind: DataMember ( LF_MEMBER )
	.short	0x3                             # Attrs: Public
	.long	0x13                            # Type: __int64
	.short	0x0                             # FieldOffset
	.asciz	"QuadPart"                      # Name
	.byte	241
	.short	0x1510                          # Member kind: NestedType ( LF_NESTTYPE )
	.short	0x0                             # Padding
	.long	0x106f                          # Type: _LARGE_INTEGER::<unnamed-tag>
	.byte	0                               # Name
	.byte	243
	.byte	242
	.byte	241
	# Union (0x1073)
	.short	0x1e                            # Record length
	.short	0x1506                          # Record kind: LF_UNION
	.short	0x5                             # MemberCount
	.short	0x410                           # Properties ( ContainsNestedClass (0x10) | Sealed (0x400) )
	.long	0x1072                          # FieldList: <field list>
	.short	0x8                             # SizeOf
	.asciz	"_LARGE_INTEGER"                # Name
	.byte	243
	.byte	242
	.byte	241
	# UdtSourceLine (0x1074)
	.short	0xe                             # Record length
	.short	0x1606                          # Record kind: LF_UDT_SRC_LINE
	.long	0x1073                          # UDT: _LARGE_INTEGER
	.long	0x1070                          # SourceFile: C:\Users\Sofi Budman\AppData\Local\Programs\Python\Python312\Lib\site-packages\ziglang\lib\libc\include\any-windows-any\winnt.h
	.long	0x216                           # LineNumber
	# Array (0x1075)
	.short	0xe                             # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x603                           # ElementType: void*
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x800                           # SizeOf
	.byte	0                               # Name
	.byte	241
	# Modifier (0x1076)
	.short	0xa                             # Record length
	.short	0x1001                          # Record kind: LF_MODIFIER
	.long	0x70                            # ModifiedType: char
	.short	0x1                             # Modifiers ( Const (0x1) )
	.byte	242
	.byte	241
	# Pointer (0x1077)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x1076                          # PointeeType: const char
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# ArgList (0x1078)
	.short	0xe                             # Record length
	.short	0x1201                          # Record kind: LF_ARGLIST
	.long	0x2                             # NumArgs
	.long	0x1077                          # Argument: const char*
	.long	0x623                           # Argument: unsigned __int64*
	# Procedure (0x1079)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x620                           # ReturnType: unsigned char*
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x2                             # NumParameters
	.long	0x1078                          # ArgListType: (const char*, unsigned __int64*)
	# FuncId (0x107A)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1079                          # FunctionType: unsigned char* (const char*, unsigned __int64*)
	.asciz	"slurp"                         # Name
	.byte	242
	.byte	241
	# Procedure (0x107B)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x22                            # ReturnType: unsigned long
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x1                             # NumParameters
	.long	0x100b                          # ArgListType: (void*)
	# FuncId (0x107C)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x107b                          # FunctionType: unsigned long (void*)
	.asciz	"wthread"                       # Name
	# Array (0x107D)
	.short	0xe                             # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x21                            # ElementType: unsigned short
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x200                           # SizeOf
	.byte	0                               # Name
	.byte	241
	# Array (0x107E)
	.short	0xe                             # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x20                            # ElementType: unsigned char
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x100                           # SizeOf
	.byte	0                               # Name
	.byte	241
	# Array (0x107F)
	.short	0xe                             # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x23                            # ElementType: unsigned __int64
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x800                           # SizeOf
	.byte	0                               # Name
	.byte	241
	# Array (0x1080)
	.short	0xe                             # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x74                            # ElementType: int
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x7c                            # SizeOf
	.byte	0                               # Name
	.byte	241
	# Array (0x1081)
	.short	0xe                             # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x75                            # ElementType: unsigned
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x10                            # SizeOf
	.byte	0                               # Name
	.byte	241
	# Pointer (0x1082)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x1013                          # PointeeType
	.long	0x1100c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8, isRestricted ]
	# Array (0x1083)
	.short	0xe                             # Record length
	.short	0x1503                          # Record kind: LF_ARRAY
	.long	0x105a                          # ElementType: const Enc
	.long	0x23                            # IndexType: unsigned __int64
	.short	0x1000                          # SizeOf
	.byte	0                               # Name
	.byte	241
	# Pointer (0x1084)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x1083                          # PointeeType
	.long	0x1100c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8, isRestricted ]
	# Pointer (0x1085)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x1019                          # PointeeType: Enc
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# Pointer (0x1086)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x1045                          # PointeeType: const Dec
	.long	0x1100c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8, isRestricted ]
	# Pointer (0x1087)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x101c                          # PointeeType: Dec
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# FuncId (0x1088)
	.short	0x16                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x1038                          # FunctionType: unsigned __int64 (Scratch*, const unsigned char*, const unsigned char*, const unsigned char*, unsigned __int64, unsigned char*)
	.asciz	"enc_block16"                   # Name
	# Pointer (0x1089)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x1016                          # PointeeType
	.long	0x1100c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8, isRestricted ]
	# Procedure (0x108A)
	.short	0xe                             # Record length
	.short	0x1008                          # Record kind: LF_PROCEDURE
	.long	0x75                            # ReturnType: unsigned
	.byte	0x0                             # CallingConvention: NearC
	.byte	0x0                             # FunctionOptions
	.short	0x1                             # NumParameters
	.long	0x103c                          # ArgListType: (unsigned)
	# FuncId (0x108B)
	.short	0x12                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x108a                          # FunctionType: unsigned (unsigned)
	.asciz	"ilog2q"                        # Name
	.byte	241
	# FuncId (0x108C)
	.short	0x16                            # Record length
	.short	0x1601                          # Record kind: LF_FUNC_ID
	.long	0x0                             # ParentScope
	.long	0x102f                          # FunctionType: void (Scratch*, const unsigned char*, const unsigned char*, const unsigned char*, unsigned char* __restrict, unsigned __int64)
	.asciz	"dec_block16"                   # Name
	# Pointer (0x108D)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x620                           # PointeeType: unsigned char*
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# Modifier (0x108E)
	.short	0xa                             # Record length
	.short	0x1001                          # Record kind: LF_MODIFIER
	.long	0x12                            # ModifiedType: long
	.short	0x2                             # Modifiers ( Volatile (0x2) )
	.byte	242
	.byte	241
	# Pointer (0x108F)
	.short	0xa                             # Record length
	.short	0x1002                          # Record kind: LF_POINTER
	.long	0x1083                          # PointeeType
	.long	0x1000c                         # Attrs: [ Type: Near64, Mode: Pointer, SizeOf: 8 ]
	# StringId (0x1090)
	.short	0x26                            # Record length
	.short	0x1605                          # Record kind: LF_STRING_ID
	.long	0x0                             # Id
	.asciz	"C:/tmp/industry/checkpoints/src" # StringData
	# StringId (0x1091)
	.short	0x12                            # Record length
	.short	0x1605                          # Record kind: LF_STRING_ID
	.long	0x0                             # Id
	.asciz	"fd4clean.c"                    # StringData
	.byte	241
	# StringId (0x1092)
	.short	0xa                             # Record length
	.short	0x1605                          # Record kind: LF_STRING_ID
	.long	0x0                             # Id
	.byte	0                               # StringData
	.byte	243
	.byte	242
	.byte	241
	# StringId (0x1093)
	.short	0x66                            # Record length
	.short	0x1605                          # Record kind: LF_STRING_ID
	.long	0x0                             # Id
	.asciz	"C:/Users/Sofi Budman/AppData/Local/Programs/Python/Python312/Lib/site-packages/ziglang/zig.exe" # StringData
	.byte	241
	# StringId (0x1094)
	.short	0x201a                          # Record length
	.short	0x1605                          # Record kind: LF_STRING_ID
	.long	0x0                             # Id
	.asciz	"\"-cc1\" \"-triple\" \"x86_64-unknown-windows-gnu\" \"-O2\" \"-S\" \"-disable-free\" \"-clear-ast-before-backend\" \"-disable-llvm-verifier\" \"-discard-value-names\" \"-mrelocation-model\" \"pic\" \"-pic-level\" \"2\" \"-mframe-pointer=all\" \"-fmath-errno\" \"-ffp-contract=on\" \"-fno-rounding-math\" \"-mconstructor-aliases\" \"-mms-bitfields\" \"-funwind-tables=2\" \"-fno-sized-deallocation\" \"-fno-use-init-array\" \"-target-cpu\" \"x86-64\" \"-mllvm\" \"-x86-asm-syntax=intel\" \"-inline-asm=intel\" \"-tune-cpu\" \"generic\" \"-gno-column-info\" \"-gcodeview\" \"-debug-info-kind=constructor\" \"-debugger-tuning=gdb\" \"-fdebug-compilation-dir=C:/tmp/industry/checkpoints/src\" \"-fcoverage-compilation-dir=C:/tmp/industry/checkpoints/src\" \"-nostdsysteminc\" \"-nobuiltininc\" \"-resource-dir\" \"C:/Users/Sofi Budman/AppData/Local/Programs/Python/Python312/Lib/site-packages/lib/clang/21\" \"-dependency-file\" \"C:\\\\Users\\\\Sofi Budman\\\\AppData\\\\Local\\\\zig\\\\tmp\\\\5e9618cf4bf4450f-fd4clean.s.d\" \"-MT\" \"C:\\\\Users\\\\Sofi\\\\ Budman\\\\AppData\\\\Local\\\\zig\\\\tmp\\\\5e9618cf4bf4450f-fd4clean.s\" \"-sys-header-deps\" \"-MV\" \"-isystem\" \"C:\\\\Users\\\\Sofi Budman\\\\AppData\\\\Local\\\\Programs\\\\Python\\\\Python312\\\\Lib\\\\site-packages\\\\ziglang\\\\lib\\\\include\" \"-isystem\" \"C:\\\\Users\\\\Sofi Budman\\\\AppData\\\\Local\\\\Programs\\\\Python\\\\Python312\\\\Lib\\\\site-packages\\\\ziglang\\\\lib\\\\libc\\\\include\\\\x86_64-windows-gnu\" \"-isystem\" \"C:\\\\Users\\\\Sofi Budman\\\\AppData\\\\Local\\\\Programs\\\\Python\\\\Python312\\\\Lib\\\\site-packages\\\\ziglang\\\\lib\\\\libc\\\\include\\\\generic-mingw\" \"-isystem\" \"C:\\\\Users\\\\Sofi Budman\\\\AppData\\\\Local\\\\Programs\\\\Python\\\\Python312\\\\Lib\\\\site-packages\\\\ziglang\\\\lib\\\\libc\\\\include\\\\x86_64-windows-any\" \"-isystem\" \"C:\\\\Users\\\\Sofi Budman\\\\AppData\\\\Local\\\\Programs\\\\Python\\\\Python312\\\\Lib\\\\site-packages\\\\ziglang\\\\lib\\\\libc\\\\include\\\\any-windows-any\" \"-D\" \"NDEBUG\" \"-D\" \"__MSVCRT_VERSION__=0xE00\" \"-D\" \"_WIN32_WINNT=0x0a00\" \"-Wno-pragma-pack\" \"-Werror=date-time\" \"-ferror-limit\" \"19\" \"-fno-use-cxa-atexit\" \"-fgnuc-version=4.2.1\" \"-fskip-odr-check-in-gmf\" \"-exception-model=seh\" \"-fno-spell-checking\" \"-vectorize-loops\" \"-vectorize-slp\" \"-target-cpu\" \"alderlake\" \"-target-feature\" \"-16bit-mode\" \"-target-feature\" \"-32bit-mode\" \"-target-feature\" \"+64bit\" \"-target-feature\" \"+adx\" \"-target-feature\" \"+aes\" \"-target-feature\" \"+allow-light-256-bit\" \"-target-feature\" \"-amx-avx512\" \"-target-feature\" \"-amx-bf16\" \"-target-feature\" \"-amx-complex\" \"-target-feature\" \"-amx-fp16\" \"-target-feature\" \"-amx-fp8\" \"-target-feature\" \"-amx-int8\" \"-target-feature\" \"-amx-movrs\" \"-target-feature\" \"-amx-tf32\" \"-target-feature\" \"-amx-tile\" \"-target-feature\" \"-amx-transpose\" \"-target-feature\" \"+avx\" \"-target-feature\" \"-avx10.1-512\" \"-target-feature\" \"-avx10.2-512\" \"-target-feature\" \"+avx2\" \"-target-feature\" \"-avx512bf16\" \"-target-feature\" \"-avx512bitalg\" \"-target-feature\" \"-avx512bw\" \"-target-feature\" \"-avx512cd\" \"-target-feature\" \"-avx512dq\" \"-target-feature\" \"-avx512f\" \"-target-feature\" \"-avx512fp16\" \"-target-feature\" \"-avx512ifma\" \"-target-feature\" \"-avx512vbmi\" \"-target-feature\" \"-avx512vbmi2\" \"-target-feature\" \"-avx512vl\" \"-target-feature\" \"-avx512vnni\" \"-target-feature\" \"-avx512vp2intersect\" \"-target-feature\" \"-avx512vpopcntdq\" \"-target-feature\" \"-avxifma\" \"-target-feature\" \"-avxneconvert\" \"-target-feature\" \"+avxvnni\" \"-target-feature\" \"-avxvnniint16\" \"-target-feature\" \"-avxvnniint8\" \"-target-feature\" \"+bmi\" \"-target-feature\" \"+bmi2\" \"-target-feature\" \"-branch-hint\" \"-target-feature\" \"-branchfusion\" \"-target-feature\" \"-ccmp\" \"-target-feature\" \"-cf\" \"-target-feature\" \"-cldemote\" \"-target-feature\" \"+clflushopt\" \"-target-feature\" \"+clwb\" \"-target-feature\" \"-clzero\" \"-target-feature\" \"+cmov\" \"-target-feature\" \"-cmpccxadd\" \"-target-feature\" \"+crc32\" \"-target-feature\" \"+cx16\" \"-target-feature\" \"+cx8\" \"-target-feature\" \"-egpr\" \"-target-feature\" \"-enqcmd\" \"-target-feature\" \"-ermsb\" \"-target-feature\" \"-evex512\" \"-target-feature\" \"+f16c\" \"-target-feature\" \"-false-deps-getmant\" \"-target-feature\" \"-false-deps-lzcnt-tzcnt\" \"-target-feature\" \"-false-deps-mulc\" \"-target-feature\" \"-false-deps-mullq\" \"-target-feature\" \"+false-deps-perm\" \"-target-feature\" \"+false-deps-popcnt\" \"-target-feature\" \"-false-deps-range\" \"-target-feature\" \"-fast-11bytenop\" \"-target-feature\" \"+fast-15bytenop\" \"-target-feature\" \"-fast-7bytenop\" \"-target-feature\" \"-fast-bextr\" \"-target-feature\" \"-fast-dpwssd\" \"-target-feature\" \"+fast-gather\" \"-target-feature\" \"-fast-hops\" \"-target-feature\" \"-fast-imm16\" \"-target-feature\" \"-fast-lzcnt\" \"-target-feature\" \"-fast-movbe\" \"-target-feature\" \"+fast-scalar-fsqrt\" \"-target-feature\" \"-fast-scalar-shift-masks\" \"-target-feature\" \"+fast-shld-rotate\" \"-target-feature\" \"+fast-variable-crosslane-shuffle\" \"-target-feature\" \"+fast-variable-perlane-shuffle\" \"-target-feature\" \"+fast-vector-fsqrt\" \"-target-feature\" \"-fast-vector-shift-masks\" \"-target-feature\" \"-faster-shift-than-shuffle\" \"-target-feature\" \"+fma\" \"-target-feature\" \"-fma4\" \"-target-feature\" \"+fsgsbase\" \"-target-feature\" \"-fsrm\" \"-target-feature\" \"+fxsr\" \"-target-feature\" \"+gfni\" \"-target-feature\" \"-harden-sls-ijmp\" \"-target-feature\" \"-harden-sls-ret\" \"-target-feature\" \"+hreset\" \"-target-feature\" \"-idivl-to-divb\" \"-target-feature\" \"+idivq-to-divl\" \"-target-feature\" \"-inline-asm-use-gpr32\" \"-target-feature\" \"+invpcid\" \"-target-feature\" \"-kl\" \"-target-feature\" \"-lea-sp\" \"-target-feature\" \"-lea-uses-ag\" \"-target-feature\" \"-lvi-cfi\" \"-target-feature\" \"-lvi-load-hardening\" \"-target-feature\" \"-lwp\" \"-target-feature\" \"+lzcnt\" \"-target-feature\" \"+macrofusion\" \"-target-feature\" \"+mmx\" \"-target-feature\" \"+movbe\" \"-target-feature\" \"+movdir64b\" \"-target-feature\" \"+movdiri\" \"-target-feature\" \"-movrs\" \"-target-feature\" \"-mwaitx\" \"-target-feature\" \"-ndd\" \"-target-feature\" \"-nf\" \"-target-feature\" \"-no-bypass-delay\" \"-target-feature\" \"+no-bypass-delay-blend\" \"-target-feature\" \"+no-bypass-delay-mov\" \"-target-feature\" \"+no-bypass-delay-shuffle\" \"-target-feature\" \"+nopl\" \"-target-feature\" \"-pad-short-functions\" \"-target-feature\" \"+pclmul\" \"-target-feature\" \"-pconfig\" \"-target-feature\" \"-pku\" \"-target-feature\" \"+popcnt\" \"-target-feature\" \"-ppx\" \"-target-feature\" \"-prefer-128-bit\" \"-target-feature\" \"-prefer-256-bit\" \"-target-feature\" \"-prefer-mask-registers\" \"-target-feature\" \"+prefer-movmsk-over-vtest\" \"-target-feature\" \"-prefer-no-gather\" \"-target-feature\" \"-prefer-no-scatter\" \"-target-feature\" \"-prefetchi\" \"-target-feature\" \"+prfchw\" \"-target-feature\" \"+ptwrite\" \"-target-feature\" \"-push2pop2\" \"-target-feature\" \"-raoint\" \"-target-feature\" \"+rdpid\" \"-target-feature\" \"-rdpru\" \"-target-feature\" \"+rdrnd\" \"-target-feature\" \"+rdseed\" \"-target-feature\" \"-retpoline\" \"-target-feature\" \"-retpoline-external-thunk\" \"-target-feature\" \"-retpoline-indirect-branches\" \"-target-feature\" \"-retpoline-indirect-calls\" \"-target-feature\" \"-rtm\" \"-target-feature\" \"+sahf\" \"-target-feature\" \"-sbb-dep-breaking\" \"-target-feature\" \"+serialize\" \"-target-feature\" \"-seses\" \"-target-feature\" \"-sgx\" \"-target-feature\" \"+sha\" \"-target-feature\" \"-sha512\" \"-target-feature\" \"+shstk\" \"-target-feature\" \"+slow-3ops-lea\" \"-target-feature\" \"-slow-incdec\" \"-target-feature\" \"-slow-lea\" \"-target-feature\" \"-slow-pmaddwd\" \"-target-feature\" \"-slow-pmulld\" \"-target-feature\" \"-slow-shld\" \"-target-feature\" \"-slow-two-mem-ops\" \"-target-feature\" \"-slow-unaligned-mem-16\" \"-target-feature\" \"-slow-unaligned-mem-32\" \"-target-feature\" \"-sm3\" \"-target-feature\" \"-sm4\" \"-target-feature\" \"+sse\" \"-target-feature\" \"+sse2\" \"-target-feature\" \"+sse3\" \"-target-feature\" \"+sse4.1\" \"-target-feature\" \"+sse4.2\" \"-target-feature\" \"-sse4a\" \"-target-feature\" \"-sse-unaligned-mem\" \"-target-feature\" \"+ssse3\" \"-target-feature\" \"-tagged-globals\" \"-target-feature\" \"-tbm\" \"-target-feature\" \"-tsxldtrk\" \"-target-feature\" \"+tuning-fast-imm-vector-shift\" \"-target-feature\" \"-uintr\" \"-target-feature\" \"-use-glm-div-sqrt-costs\" \"-target-feature\" \"-use-slm-arith-costs\" \"-target-feature\" \"-usermsr\" \"-target-feature\" \"+vaes\" \"-target-feature\" \"+vpclmulqdq\" \"-target-feature\" \"+vzeroupper\" \"-target-feature\" \"+waitpkg\" \"-target-feature\" \"-wbnoinvd\" \"-target-feature\" \"-widekl\" \"-target-feature\" \"+x87\" \"-target-feature\" \"-xop\" \"-target-feature\" \"+xsave\" \"-target-feature\" \"+xsavec\" \"-target-feature\" \"+xsaveopt\" \"-target-feature\" \"+xsaves\" \"-target-feature\" \"-zu\" \"-faddrsig\" \"-x\" \"c\"" # StringData
	.byte	242
	.byte	241
	# BuildInfo (0x1095)
	.short	0x1a                            # Record length
	.short	0x1603                          # Record kind: LF_BUILDINFO
	.short	0x5                             # NumArgs
	.long	0x1090                          # Argument: C:/tmp/industry/checkpoints/src
	.long	0x1093                          # Argument: C:/Users/Sofi Budman/AppData/Local/Programs/Python/Python312/Lib/site-packages/ziglang/zig.exe
	.long	0x1091                          # Argument: fd4clean.c
	.long	0x1092                          # Argument
	.long	0x1094                          # Argument: "-cc1" "-triple" "x86_64-unknown-windows-gnu" "-O2" "-S" "-disable-free" "-clear-ast-before-backend" "-disable-llvm-verifier" "-discard-value-names" "-mrelocation-model" "pic" "-pic-level" "2" "-mframe-pointer=all" "-fmath-errno" "-ffp-contract=on" "-fno-rounding-math" "-mconstructor-aliases" "-mms-bitfields" "-funwind-tables=2" "-fno-sized-deallocation" "-fno-use-init-array" "-target-cpu" "x86-64" "-mllvm" "-x86-asm-syntax=intel" "-inline-asm=intel" "-tune-cpu" "generic" "-gno-column-info" "-gcodeview" "-debug-info-kind=constructor" "-debugger-tuning=gdb" "-fdebug-compilation-dir=C:/tmp/industry/checkpoints/src" "-fcoverage-compilation-dir=C:/tmp/industry/checkpoints/src" "-nostdsysteminc" "-nobuiltininc" "-resource-dir" "C:/Users/Sofi Budman/AppData/Local/Programs/Python/Python312/Lib/site-packages/lib/clang/21" "-dependency-file" "C:\\Users\\Sofi Budman\\AppData\\Local\\zig\\tmp\\5e9618cf4bf4450f-fd4clean.s.d" "-MT" "C:\\Users\\Sofi\\ Budman\\AppData\\Local\\zig\\tmp\\5e9618cf4bf4450f-fd4clean.s" "-sys-header-deps" "-MV" "-isystem" "C:\\Users\\Sofi Budman\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\ziglang\\lib\\include" "-isystem" "C:\\Users\\Sofi Budman\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\ziglang\\lib\\libc\\include\\x86_64-windows-gnu" "-isystem" "C:\\Users\\Sofi Budman\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\ziglang\\lib\\libc\\include\\generic-mingw" "-isystem" "C:\\Users\\Sofi Budman\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\ziglang\\lib\\libc\\include\\x86_64-windows-any" "-isystem" "C:\\Users\\Sofi Budman\\AppData\\Local\\Programs\\Python\\Python312\\Lib\\site-packages\\ziglang\\lib\\libc\\include\\any-windows-any" "-D" "NDEBUG" "-D" "__MSVCRT_VERSION__=0xE00" "-D" "_WIN32_WINNT=0x0a00" "-Wno-pragma-pack" "-Werror=date-time" "-ferror-limit" "19" "-fno-use-cxa-atexit" "-fgnuc-version=4.2.1" "-fskip-odr-check-in-gmf" "-exception-model=seh" "-fno-spell-checking" "-vectorize-loops" "-vectorize-slp" "-target-cpu" "alderlake" "-target-feature" "-16bit-mode" "-target-feature" "-32bit-mode" "-target-feature" "+64bit" "-target-feature" "+adx" "-target-feature" "+aes" "-target-feature" "+allow-light-256-bit" "-target-feature" "-amx-avx512" "-target-feature" "-amx-bf16" "-target-feature" "-amx-complex" "-target-feature" "-amx-fp16" "-target-feature" "-amx-fp8" "-target-feature" "-amx-int8" "-target-feature" "-amx-movrs" "-target-feature" "-amx-tf32" "-target-feature" "-amx-tile" "-target-feature" "-amx-transpose" "-target-feature" "+avx" "-target-feature" "-avx10.1-512" "-target-feature" "-avx10.2-512" "-target-feature" "+avx2" "-target-feature" "-avx512bf16" "-target-feature" "-avx512bitalg" "-target-feature" "-avx512bw" "-target-feature" "-avx512cd" "-target-feature" "-avx512dq" "-target-feature" "-avx512f" "-target-feature" "-avx512fp16" "-target-feature" "-avx512ifma" "-target-feature" "-avx512vbmi" "-target-feature" "-avx512vbmi2" "-target-feature" "-avx512vl" "-target-feature" "-avx512vnni" "-target-feature" "-avx512vp2intersect" "-target-feature" "-avx512vpopcntdq" "-target-feature" "-avxifma" "-target-feature" "-avxneconvert" "-target-feature" "+avxvnni" "-target-feature" "-avxvnniint16" "-target-feature" "-avxvnniint8" "-target-feature" "+bmi" "-target-feature" "+bmi2" "-target-feature" "-branch-hint" "-target-feature" "-branchfusion" "-target-feature" "-ccmp" "-target-feature" "-cf" "-target-feature" "-cldemote" "-target-feature" "+clflushopt" "-target-feature" "+clwb" "-target-feature" "-clzero" "-target-feature" "+cmov" "-target-feature" "-cmpccxadd" "-target-feature" "+crc32" "-target-feature" "+cx16" "-target-feature" "+cx8" "-target-feature" "-egpr" "-target-feature" "-enqcmd" "-target-feature" "-ermsb" "-target-feature" "-evex512" "-target-feature" "+f16c" "-target-feature" "-false-deps-getmant" "-target-feature" "-false-deps-lzcnt-tzcnt" "-target-feature" "-false-deps-mulc" "-target-feature" "-false-deps-mullq" "-target-feature" "+false-deps-perm" "-target-feature" "+false-deps-popcnt" "-target-feature" "-false-deps-range" "-target-feature" "-fast-11bytenop" "-target-feature" "+fast-15bytenop" "-target-feature" "-fast-7bytenop" "-target-feature" "-fast-bextr" "-target-feature" "-fast-dpwssd" "-target-feature" "+fast-gather" "-target-feature" "-fast-hops" "-target-feature" "-fast-imm16" "-target-feature" "-fast-lzcnt" "-target-feature" "-fast-movbe" "-target-feature" "+fast-scalar-fsqrt" "-target-feature" "-fast-scalar-shift-masks" "-target-feature" "+fast-shld-rotate" "-target-feature" "+fast-variable-crosslane-shuffle" "-target-feature" "+fast-variable-perlane-shuffle" "-target-feature" "+fast-vector-fsqrt" "-target-feature" "-fast-vector-shift-masks" "-target-feature" "-faster-shift-than-shuffle" "-target-feature" "+fma" "-target-feature" "-fma4" "-target-feature" "+fsgsbase" "-target-feature" "-fsrm" "-target-feature" "+fxsr" "-target-feature" "+gfni" "-target-feature" "-harden-sls-ijmp" "-target-feature" "-harden-sls-ret" "-target-feature" "+hreset" "-target-feature" "-idivl-to-divb" "-target-feature" "+idivq-to-divl" "-target-feature" "-inline-asm-use-gpr32" "-target-feature" "+invpcid" "-target-feature" "-kl" "-target-feature" "-lea-sp" "-target-feature" "-lea-uses-ag" "-target-feature" "-lvi-cfi" "-target-feature" "-lvi-load-hardening" "-target-feature" "-lwp" "-target-feature" "+lzcnt" "-target-feature" "+macrofusion" "-target-feature" "+mmx" "-target-feature" "+movbe" "-target-feature" "+movdir64b" "-target-feature" "+movdiri" "-target-feature" "-movrs" "-target-feature" "-mwaitx" "-target-feature" "-ndd" "-target-feature" "-nf" "-target-feature" "-no-bypass-delay" "-target-feature" "+no-bypass-delay-blend" "-target-feature" "+no-bypass-delay-mov" "-target-feature" "+no-bypass-delay-shuffle" "-target-feature" "+nopl" "-target-feature" "-pad-short-functions" "-target-feature" "+pclmul" "-target-feature" "-pconfig" "-target-feature" "-pku" "-target-feature" "+popcnt" "-target-feature" "-ppx" "-target-feature" "-prefer-128-bit" "-target-feature" "-prefer-256-bit" "-target-feature" "-prefer-mask-registers" "-target-feature" "+prefer-movmsk-over-vtest" "-target-feature" "-prefer-no-gather" "-target-feature" "-prefer-no-scatter" "-target-feature" "-prefetchi" "-target-feature" "+prfchw" "-target-feature" "+ptwrite" "-target-feature" "-push2pop2" "-target-feature" "-raoint" "-target-feature" "+rdpid" "-target-feature" "-rdpru" "-target-feature" "+rdrnd" "-target-feature" "+rdseed" "-target-feature" "-retpoline" "-target-feature" "-retpoline-external-thunk" "-target-feature" "-retpoline-indirect-branches" "-target-feature" "-retpoline-indirect-calls" "-target-feature" "-rtm" "-target-feature" "+sahf" "-target-feature" "-sbb-dep-breaking" "-target-feature" "+serialize" "-target-feature" "-seses" "-target-feature" "-sgx" "-target-feature" "+sha" "-target-feature" "-sha512" "-target-feature" "+shstk" "-target-feature" "+slow-3ops-lea" "-target-feature" "-slow-incdec" "-target-feature" "-slow-lea" "-target-feature" "-slow-pmaddwd" "-target-feature" "-slow-pmulld" "-target-feature" "-slow-shld" "-target-feature" "-slow-two-mem-ops" "-target-feature" "-slow-unaligned-mem-16" "-target-feature" "-slow-unaligned-mem-32" "-target-feature" "-sm3" "-target-feature" "-sm4" "-target-feature" "+sse" "-target-feature" "+sse2" "-target-feature" "+sse3" "-target-feature" "+sse4.1" "-target-feature" "+sse4.2" "-target-feature" "-sse4a" "-target-feature" "-sse-unaligned-mem" "-target-feature" "+ssse3" "-target-feature" "-tagged-globals" "-target-feature" "-tbm" "-target-feature" "-tsxldtrk" "-target-feature" "+tuning-fast-imm-vector-shift" "-target-feature" "-uintr" "-target-feature" "-use-glm-div-sqrt-costs" "-target-feature" "-use-slm-arith-costs" "-target-feature" "-usermsr" "-target-feature" "+vaes" "-target-feature" "+vpclmulqdq" "-target-feature" "+vzeroupper" "-target-feature" "+waitpkg" "-target-feature" "-wbnoinvd" "-target-feature" "-widekl" "-target-feature" "+x87" "-target-feature" "-xop" "-target-feature" "+xsave" "-target-feature" "+xsavec" "-target-feature" "+xsaveopt" "-target-feature" "+xsaves" "-target-feature" "-zu" "-faddrsig" "-x" "c"
	.byte	242
	.byte	241
	.addrsig
	.addrsig_sym wthread
	.addrsig_sym nextjob
