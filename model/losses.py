import torch


def PoseDis(s0, t0, R0, s1, t1, R1):
    '''
    r1, r2: b*6
    t1, t2: b*3
    s1, s2: b*3
    '''
    dis_r = torch.mean(torch.norm(R0 - R1, dim=1))
    dis_t = torch.mean(torch.norm(t0 - t1, dim=1))
    dis_s = torch.mean(torch.norm(s0 - s1, dim=1))

    return dis_r + dis_t + dis_s
