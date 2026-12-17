import torch


def get_loro_update_fn(type):
    if type == "eucl":

        def loro_update_fn(optimizer, M, N, dM, dN, use_exact_loro):

            lr_M = optimizer.state[M]["lr"]
            wd_M = optimizer.state[M]["wd"]

            lr_N = optimizer.state[N]["lr"]
            wd_N = optimizer.state[N]["wd"]

            M -= lr_M * dM
            N -= lr_N * dN

            if wd_M > 0:
                M -= lr_M * wd_M * M
            if wd_N > 0:
                N -= lr_N * wd_N * N

            return M, N

        return loro_update_fn

    elif type == "loro":

        def loro_update_fn(optimizer, M, N, dM, dN, use_exact_loro):

            lr_M = optimizer.state[M]["lr"]
            lr_mul_M = optimizer.state[M]["lr_scaler"]
            wd_M = optimizer.state[M]["wd"]

            lr_N = optimizer.state[N]["lr"]
            lr_mul_N = optimizer.state[N]["lr_scaler"]
            wd_N = optimizer.state[N]["wd"]

            assert lr_M == lr_N
            lr = lr_M
            lr_mul = (lr_mul_M + lr_mul_N) * 0.5

            if not use_exact_loro:
                M -= lr_M * lr_mul_M * dM
                N -= lr_N * lr_mul_N * dN

                if wd_M > 0:
                    M -= lr_M * wd_M * M
                if wd_N > 0:
                    N -= lr_N * wd_N * N

                return M, N

            n, r = M.shape
            dtype = M.dtype
            M, N = M.float(), N.float()
            dM, dN = dM.float(), dN.float()

            U, Rm = torch.linalg.qr(M)
            V, Rn = torch.linalg.qr(N)

            G_x_V = torch.linalg.solve(Rn.T, dM.T).T
            Ut_x_G = torch.linalg.solve(Rm.T, dN.T)

            K0 = Ut_x_G @ V
            Y1 = (Ut_x_G - Ut_x_G @ V @ V.T).T
            Y2 = G_x_V - U @ U.T @ G_x_V
            del G_x_V, Ut_x_G

            Q1, K1 = torch.linalg.qr(Y1)
            Q2, K2 = torch.linalg.qr(Y2)

            Sigma_row1 = torch.cat([K0, K1.T], dim=1)
            Sigma_row2 = torch.cat([K2, torch.zeros(r, r).to(K0)], dim=1)
            del K0, K1, K2
            Sigma = torch.cat([Sigma_row1, Sigma_row2], dim=0)
            del Sigma_row1, Sigma_row2

            S_aug = torch.zeros(2 * r, 2 * r).to(Sigma)
            S_aug[:r, :r] = Rm @ Rn.T

            U_sig, S_sig, V_sig = torch.svd(S_aug - lr * Sigma)
            del Sigma, S_aug
            S_sig_sqrt = S_sig.pow(0.5).diag()[:, :r]
            M_new = torch.cat([U, Q2], dim=1) @ U_sig @ S_sig_sqrt
            N_new = torch.cat([V, Q1], dim=1) @ V_sig @ S_sig_sqrt
            del U_sig, S_sig, V_sig, U, V, Q1, Q2

            return M_new.to(dtype), N_new.to(dtype)

        return loro_update_fn
    else:
        raise ValueError(f"Invalid LORO update type: {type}")
