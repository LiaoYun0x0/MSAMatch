import torch
import torch.nn.functional as F

class MatchingLoss(object):
    def __init__(self,use_nll=False,use_epipolar=False):
        self.EPSILON = 1e-6
        self.error_thresh = 0.2
        self.use_epipolar=use_epipolar
        self.use_nll = use_nll

    def focal_ce_loss(self,conf,conf_gt,alpha=[0.25,0.25],gamma=[2,2]):
        pos_mask = conf_gt == 1
        conf = torch.clamp(conf, self.EPSILON, 1-self.EPSILON)
        if pos_mask.any():
            pos_conf = conf[pos_mask]
            loss_pos = - alpha[0] * torch.pow(1 - pos_conf, gamma[0]) * pos_conf.log()
            loss_pos = loss_pos.mean()
        else:
            loss_pos = conf.sum() * 0
        # neg_mask = conf_gt == 0
        # if neg_mask.any():
        #     neg_conf = conf[neg_mask]
        #     loss_neg = - alpha[1] * torch.pow(neg_conf, gamma[1]) * (1-neg_conf).log()
        #     loss_neg = loss_neg.mean()
        # else:
        #     loss_neg = conf.sum() * 0
        # loss_neg = conf[conf_gt==0].sum() * 0
        loss = loss_pos #+ loss_neg
        return loss

    
    def sampson_loss(self,p0, p1, F):
        """
        p0,p1 : (n, 3, 1)
        F: (n, 3, 3)
        """
        FT_p1 = F.transpose(1,2) @ p1
        F_p0 = F @ p0
        denominator = (p1.transpose(1,2) @ F_p0)[:,0,0] ** 2
        numerator = (F_p0[:,:2,0] ** 2).sum(dim=1) + (FT_p1[:,:2,0] ** 2).sum(dim=1)
        sampsom_loss = denominator / (numerator + self.EPSILON)
        return sampsom_loss

    def ce_loss(self, yp,y):
        pos_mask, neg_mask = y==1, y==0
        pos_yp = yp[pos_mask]
        neg_yp = yp[neg_mask]
        loss_pos = -torch.pow(1-pos_yp,2) * pos_yp.log()
        loss_neg = -torch.pow(neg_yp,2) * (1-neg_yp).log()
        loss_ce = loss_pos.mean() + loss_neg.mean()
        return loss_ce

    def fine_loss(self,data):
        logit = data['logit']
        device = logit.device
        offsets_pred = torch.tanh(logit[...,:2])
        offsets_gt = data['offsets']
        m_pred = torch.sigmoid(logit[...,-1])
        m_gt = data['m']
        offsets_error = ((offsets_gt - offsets_pred) ** 2).sum(-1)
        m_low_error = offsets_error < self.error_thresh
        m_in_range = (torch.abs(offsets_gt) < 1).all(dim=-1)
        loss_ce = self.ce_loss(m_pred, m_gt & m_low_error)
        # loss_ce = self.ce_loss(m_pred, m & m_in_range)
        
        
        m = m_gt & m_in_range
        num_match = torch.sum(m)
        loss_offsets_error = offsets_error[m].mean() if num_match > 0 else torch.zeros((1,),device=device)
        if self.use_epipolar:
            if num_match > 0:
                off0,off1 = torch.chunk(offsets_pred * data['radius'],chunks=2,dim=0)
                coords1_p = data['coords1'] + off0
                coords0_p = data['coords0'] + off1
                b_ids = torch.tile(data['b_ids'],(2,))
                coords0 = torch.cat([coords0, coords0_p],dim=0)
                coords1 = torch.cat([coords1_p, coords1],dim=0)
                coords0_i = coords0 * 2**(data['t']+1) * data['scale0'][b_ids] + data['offsets0'][b_ids]
                coords1_i = coords1 * 2**(data['t']+1) * data['scale1'][b_ids] + data['offsets1'][b_ids]
                ones = torch.ones((coords0.shape[0],1),device=device)
                coords0_i = torch.hstack((coords0_i, ones))
                coords1_i = torch.hstack((coords1_i, ones))
                loss_sampson = self.sampson_loss(coords0_i[...,None], coords1_i[...,None], data['Fm'][b_ids])
                loss_sampson = loss_sampson[m].mean()
            else:
                loss_sampson = torch.zeros((1,),device=device)
        else:
            loss_sampson = torch.zeros((1,),device=device)
        return {
            'fine_ce': loss_ce,
            'fine_offsets': loss_offsets_error,
            'fine_epipolar': loss_sampson
        }
    
    # def gaussian_neg_log_nll_loss(self,data):
    #     logit = data['logit']
    #     device = logit.device
    #     offsets_pred = logit[...,:2]
    #     var = torch.exp(logit[...,-1])
    #     offsets_gt = data['offsets']
    #     m_in_range = (torch.abs(offsets_gt) < 1).all(dim=-1)
    #     valid_m = data['m'] & m_in_range
    #     off0,off1 = torch.chunk(offsets_pred * data['radius'],chunks=2,dim=0)
    #     coords1_p = data['coords1'] + off0
    #     coords0_p = data['coords0'] + off1
    #     b_ids = torch.tile(data['b_ids'],(2,))
    #     coords0 = torch.cat([coords0, coords0_p],dim=0)
    #     coords1 = torch.cat([coords1_p, coords1],dim=0)
    #     coords0_i = coords0 * 2**(data['t']+1) * data['scale0'][b_ids] + data['offsets0'][b_ids]
    #     coords1_i = coords1 * 2**(data['t']+1) * data['scale1'][b_ids] + data['offsets1'][b_ids]
    #     ones = torch.ones((coords0.shape[0],1),device=device)
    #     coords0_i = torch.hstack((coords0_i, ones))
    #     coords1_i = torch.hstack((coords1_i, ones))
    #     loss_sampson = self.sampson_loss(coords0_i[...,None], coords1_i[...,None], data['Fm'][b_ids])
    #     # loss_sampson = loss_sampson[m].mean()
    #     loss = 0.5 * (torch.log(2*torch.pi*var + 1) + offsets_error / var)
    #     loss = loss[m_in_range].mean()
    #     return loss
    
    def gaussian_neg_log_loss(self,data):
        logit = data['logit']
        offsets_pred = logit[...,:2]
        var = torch.exp(logit[...,-1]) + self.EPSILON
        offsets_gt = data['offsets']
        m_in_range = (torch.abs(offsets_gt) < 1).all(dim=-1) & data['m']
        offsets_error = ((offsets_gt - offsets_pred) ** 2).sum(-1)
        loss = 0.5 * (torch.log(2*torch.pi*var + 1) + offsets_error / var)
        if m_in_range.any():
            loss = loss[m_in_range].mean()
        else:
            loss = 0
        return loss
    
    def gaussian_neg_log_loss_two_stage(self,data):
        logit = data['logit']
        offsets_pred = logit[...,:2]
        var = torch.exp(logit[...,-1]) + self.EPSILON
        offsets_gt = data['offsets']
        m_in_range = (torch.abs(offsets_gt) < 1).all(dim=-1) & data['m']
        offsets_error = ((offsets_gt - offsets_pred) ** 2).sum(-1)
        loss = 0.5 * (torch.log(2*torch.pi*var + 1) + offsets_error / var)
        if m_in_range[:,:-1].any():
            # loss_stage1 = (loss[:,:16][m_in_range[:,:16]]).mean()
            loss_stage1 = (loss[:,:-1][m_in_range[:,:-1]])
            loss_stage1 = loss_stage1.mean()
        else:
            loss_stage1 = torch.tensor(0)
        if m_in_range[:,-1].any():
            # loss_stage2 = (loss[:,-1][m_in_range[:,-1]]).mean()
            loss_stage2 = (loss[:,-1][m_in_range[:,-1]])
            loss_stage2 = loss_stage2.mean()
        else:
            loss_stage2 = torch.tensor(0)
        return loss_stage1,loss_stage2
    
    def gaussian_neg_log_loss_best1(self,data):
        logit = data['logit']
        offsets_pred = logit[...,:2]
        var = torch.exp(logit[...,-1]) + self.EPSILON
        offsets_gt = data['offsets']
        m_in_range = (torch.abs(offsets_gt) < 1).all(dim=-1) & data['m']
        offsets_error = ((offsets_gt - offsets_pred) ** 2).sum(-1)
        loss = 0.5 * (torch.log(2*torch.pi*var + 1) + offsets_error / var)
        if m_in_range[:,:16].any():
            # loss_stage1 = (loss[:,:16][m_in_range[:,:16]]).mean()
            loss_stage1 = (loss[:,:16][m_in_range[:,:16]])
            loss_stage1 = loss_stage1.mean()
        else:
            loss_stage1 = torch.tensor(0)
        if m_in_range[:,16:].any():
            loss_stage2 = (loss[:,16:][m_in_range[:,16:]])
            loss_stage2 = loss_stage2.mean()
        else:
            loss_stage2 = torch.tensor(0)
        return loss_stage1,loss_stage2
    
    # def gaussian_neg_log_loss(self,data):
    #     logit = data['logit']
    #     offsets_pred = logit[...,:2]
    #     var = torch.exp(logit[...,-1]) + self.EPSILON
    #     offsets_gt = data['offsets']
    #     m_in_range = (torch.abs(offsets_gt) < 1).all(dim=-1)
    #     offsets_error = ((offsets_gt - offsets_pred) ** 2).sum(-1)
    #     loss = 0.5 * (torch.log(2*torch.pi*var + 1) + offsets_error / var)
    #     loss[~m_in_range] *= 0
    #     num_match = max(torch.sum(m_in_range),1)
    #     loss = loss.sum() / num_match
    #     return loss

    def __call__(self,data):
        loss = {"coarse" : self.focal_ce_loss(data['conf_pred'],data['conf_matrix_gt'])}
        
        if 'conf_register' in data:
            loss['coarse_register'] = self.focal_ce_loss(data['conf_register'], data['conf_matrix_gt'])
        if 'register_p0' in data:
            _,i_ids,j_ids = torch.where(data['conf_matrix_gt'])
            _p0 = data['register_p0'][:,i_ids]
            _p1 = data['register_p1'][:,j_ids]
            loss['coarse_KL'] = (_p0 * (torch.log(_p0 + self.EPSILON) - torch.log(_p1 + self.EPSILON))).mean()
        # if 'conf_pred_32' in data:
        #     loss['coarse_32'] = self.focal_ce_loss(data['conf_pred_32'], data['conf_matrix_gt_32'])
        if self.use_nll:
            if 'logit' in data:
                loss['fine_nll'] = self.gaussian_neg_log_loss(data)
                # loss_stage1,loss_stage2 = self.gaussian_neg_log_loss_two_stage(data)
                # loss['fine_nll_stage1'] = loss_stage1
                # loss['fine_nll_stage2'] = loss_stage2
            else:
                loss['fine_nll'] = 0 * loss['coarse']
        else:
            loss_fine = self.fine_loss(data)
            loss.update(loss_fine)
        return loss