"""Model registry and experiment sets for the hypothesis write-up figures (skill experiment-writeup).

Each model: label (matplotlib), colour, run per env (cube-drawer, shell game (run, eval-dir suffix), CoM bar; None =
not trained there) and a one-line description for captions. Each experiment: the models it compares (first = the
reference that sets the xi groups) and the file suffix of its figures.
"""
from figure_style import MODEL_COLOURS as MC

MODELS = {
    "ctx": dict(label=r"$P_{\mathrm{ctx}}$", colour=MC["P_ctx"], dc="dcv3red_sd3fm_h8f16_s0",
                sg=("sg04s_sd3fm_h8f16_s0", "_ema_060k"), og="ogv4_sd3fm_h8f16_s0",
                desc="the last 8 real frames, no memory"),
    "ctxht": dict(label=r"$P_{\mathrm{ctx}=h_t}$", colour=MC["P_inf"], dc="dcv3red_sd3fm_full_c32_s0",
                  sg=("sg3_sd3fm_full_s0", ""), og="ogv4_sd3fm_full_c32_s0",
                  desc="every real frame of the episode so far (shell game: trained on 0-3 swaps)"),
    "txt": dict(label=r"$P_{\mathrm{txt}}$", colour=MC["P_txt"], dc="dcv3red_sd3fm_ptxt_s0",
                sg=("sg04s_sd3fm_ptxt_s0", ""), og="ogv4_sd3fm_ptxt_s0",
                desc="the last 8 frames + the VLM-narrated event list (distilled student), encoded into AdaLN"),
    "kf": dict(label=r"$P_{\mathrm{key\text{-}frames}}$", colour=MC["P_key-frames"], dc="dcv3red_sd3fm_pkeyframes_s0",
               sg=("sg04s_sd3fm_pkeyframes_s0", ""), og="ogv4_sd3fm_pkeyframes_s0",
               desc=r"as $P_{\mathrm{txt}}$ + the latent key frame of each event (shell game: 60k steps, as $P_{\mathrm{txt}}$)"),
    "ft": dict(label=r"$P_{\mathrm{txt+ft}}$", colour=MC["P_txt"], ls=":", dc="dcv3red_sd3fm_ptxt_fu_frame_ft50k_s0",
               sg=("sg04s_sd3fm_ptxt_fu_frame_ft50k_s0", ""), og="ogv4_sd3fm_ptxt_fu_frame_ft50k_s0",
               desc=r"$P_{\mathrm{txt}}$ with its log + encoder replaced by a recurrent student distilled from it (memory "
                    r"updated every frame), then fine-tuned with the WM 50k steps with full BPTT"),
    "cont": dict(label=r"$P_{\mathrm{txt}}^{*}$", colour=MC["P_txt"], dc="dcv3red_sd3fm_ptxt_cont50k_s0",
                 sg=("sg04s_sd3fm_ptxt_cont50k_s0", ""), og="ogv4_sd3fm_ptxt_cont50k_s0",
                 desc=r"$P_{\mathrm{txt}}$ trained 50k more steps, the equal-steps control for $P_{\mathrm{txt+ft}}$ (250k in "
                      r"all; shell game 60k + 50k = 110k)"),
    "kf_cont": dict(label=r"$P_{\mathrm{key\text{-}frames}}^{*}$", colour=MC["P_key-frames"],
                    dc="dcv3red_sd3fm_pkeyframes_cont50k_s0", sg=None, og="ogv4_sd3fm_pkeyframes_cont50k_s0",
                    desc=r"$P_{\mathrm{key\text{-}frames}}$ trained 50k more steps (250k in all), the equal-steps control "
                         r"for $P_{\mathrm{key\text{-}frames+ft}}$"),
    "kf_ft": dict(label=r"$P_{\mathrm{key\text{-}frames+ft}}$", colour=MC["P_key-frames"], ls=":",
                  dc="dcv3red_sd3fm_pkeyframes_fu_frame_ft50k_s0", sg=None,
                  og="ogv4_sd3fm_pkeyframes_fu_frame_ft50k_s0",
                  desc=r"$P_{\mathrm{key\text{-}frames}}$ with its log + key frames + encoder replaced by a recurrent "
                       r"student distilled from it (memory updated every frame), fine-tuned with the WM 50k steps, full BPTT"),
    # user 2026-11-17: P_z->future (first called P_SMT, then P_future)
    "future": dict(label=r"$P_{z\rightarrow\mathrm{future}}$", colour=MC["P_future"], dc=None,
                   sg=("sg04s_sd3fm_psmt_s0", ""), og=None,
                   desc="the last 8 frames + one 512-d memory z from a frozen SMT teacher over every past frame, "
                        "pretrained to predict all future frames (uniformity 0.1), fed by AdaLN"),
    "history": dict(label=r"$P_{z\rightarrow\mathrm{history}}$", colour=MC["P_history"], dc=None,
                    sg=("sg04s_sd3fm_phist_s0", ""), og=None,
                    desc="as $P_{z\\rightarrow\\mathrm{future}}$, but the SMT memory is pretrained to reconstruct every past frame "
                         "from z alone (an autoencoder of the history)"),
    "both": dict(label=r"$P_{z\rightarrow\mathrm{history+future}}$", colour=MC["P_both"], dc=None,
                 sg=("sg04s_sd3fm_pboth_s0", ""), og=None,
                 desc="one SMT memory z pretrained with both heads: reconstruct every past frame from z alone and predict "
                      "every future frame (future frames fed causally); losses summed"),
    # user 2026-11-18: future head + a reward head (BCE on the per-frame ball reward); label is a placeholder
    "reward": dict(label=r"$P_{z\rightarrow\mathrm{future+reward}}$", colour=MC["P_reward"], dc=None,
                   sg=("sg04s_sd3fm_preward_s0", ""), og=None,
                   desc=r"as $P_{z\rightarrow\mathrm{future}}$, but the SMT target head also predicts the future per-frame "
                        r"reward (1 iff the ball is visible under a lifted cup), BCE weight 1"),
    # SMT fine-tuned with the WM (user 2026-11-18); labels are placeholders until the user names them
    "ft_post": dict(label=r"$P_{z\rightarrow\mathrm{future}}$+ft (posterior)", colour=MC["P_future"], ls=":", dc=None,
                    sg=("sg04s_sd3fm_pfuture_ft_posterior_s0", ""), og=None,
                    desc=r"$P_{z\rightarrow\mathrm{future}}$'s SMT fine-tuned with a new WM: memory = posterior update "
                         r"f(z_t, x_{t+1}, a_t), + posterior consistency (both sides live) + uniformity"),
    "ft_teacher": dict(label=r"$P_{z\rightarrow\mathrm{future}}$+ft (teacher)", colour=MC["P_future"], ls="--", dc=None,
                       sg=("sg04s_sd3fm_pfuture_ft_teacher_s0", ""), og=None,
                       desc=r"as the posterior version, but the memory is the teacher's z_{t+1} directly (no posterior)"),
    "hist_ft_post": dict(label=r"$P_{z\rightarrow\mathrm{history}}$+ft (posterior)", colour=MC["P_history"], ls=":",
                         dc=None, sg=("sg04s_sd3fm_phist_ft_posterior_s0", ""), og=None,
                         desc=r"$P_{z\rightarrow\mathrm{history}}$'s SMT fine-tuned with a new WM, posterior version (as above)"),
    # user 2026-11-24 generalisation set: P_narration = the P_txt run (VLM event log, distilled student) under the
    # user's word "narration"; P_z->future+reward+ft; the carried min-I b (docs/CARRIED_B.md, ours -> orange)
    "narr": dict(label=r"$P_{\mathrm{narration}}$", colour=MC["P_txt"], dc="dcv3red_sd3fm_ptxt_s0",
                 sg=("sg04s_sd3fm_ptxt_s0", ""), og="ogv4_sd3fm_ptxt_s0",
                 desc="narration of the history: a VLM (Qwen3.5-9B) event log, distilled into a student, read by the WM "
                      "(the P_txt run)"),
    "reward_p": dict(label=r"$P_{z\rightarrow\mathrm{future+reward}}$", colour="#C14D8A", dc="dcv3red_sd3fm_preward_s0",
                     sg=("sg04s_sd3fm_preward_s0", ""), og=None,
                     desc=r"frozen SMT memory z (512-d) trained to predict future frames and the per-frame ball reward"),
    "reward_ft": dict(label=r"$P_{z\rightarrow\mathrm{future+reward}}$ (fine-tuned)", colour="#C14D8A", ls=":", dc=None,
                      sg=("sg04s_sd3fm_preward_ft_posterior_s0", ""), og=None,
                      desc=r"$P_{z\rightarrow\mathrm{future+reward}}$'s SMT fine-tuned with a new WM, posterior version"),
    "hist_p": dict(label=r"$P_{z\rightarrow\mathrm{history}}$", colour=MC["P_key-frames"], dc=None,
                   sg=("sg04s_sd3fm_phist_s0", ""), og=None,
                   desc="frozen SMT memory z (512-d) trained to reconstruct the past frames from z alone"),
    "hist_ft": dict(label=r"$P_{z\rightarrow\mathrm{history}}$ (fine-tuned)", colour=MC["P_key-frames"], ls=":", dc=None,
                    sg=("sg04s_sd3fm_phist_ft_posterior_s0", ""), og=None,
                    desc=r"$P_{z\rightarrow\mathrm{history}}$'s SMT fine-tuned with a new WM, posterior version"),
    "states": dict(label=r"$P_{\mathrm{states}}$", colour="#E6B800", dc=None,          # yellow: user 2026-11-24
                   sg=("sg04s_sd3fm_pstates_s0", ""), og=None,
                   desc="a VLM (Qwen3.5-9B) discovers 24 hidden states and writes a belief over them; a carried "
                        "updater learns that belief from frames and actions (24-d log-belief), read by the WM"),
    # OGBar generalisation (user 2026-11-24): both marked PRELIM
    "min_i_prelim": dict(label=r"$P_{z\rightarrow\mathrm{future+reward}+\min\,I(H;Z)}$ (PRELIM)", colour=MC["P_future"],
                         dc=None, sg=None, og="ogv4_sd3fm_pbinfomog_s0",
                         desc=r"Z = an 8-d bottleneck of the OGBar $P_{z\rightarrow\mathrm{future+reward}}$ z, trained to "
                              r"keep predicting future and reward while minimising I(H; Z), carried by DMT, read by a WM "
                              r"trained from scratch (200k x 128)"),
    "ec_b": dict(label=r"carried $b$ from episode codes (PRELIM)", colour=MC["P_states"], dc=None, sg=None,
                 og="ogv4_sd3fm_epcode16_lift_s0_dmt",
                 desc="a WM learns one free 16-d code per training episode through its own prediction loss (no labels; "
                      "P_ctx start, 50 % lift batches, 50k x 128); a DMT updater learns to output that code from frames "
                      "and actions; its carried b is fed to the same frozen WM"),
    "min_i": dict(label=r"$P_{z\rightarrow\mathrm{future+reward}+\min\,I(H;Z)}$", colour=MC["P_future"], dc=None,
                  sg=("sg04s_sd3fm_pbinfomog_s0", ""), og="ogv4_sd3fm_pbinfomog_s0",
                  desc=r"Z = an 8-d bottleneck of $P_{z\rightarrow\mathrm{future+reward}}$'s z, trained to keep predicting "
                       r"future and reward while minimising I(H; Z) (H = the history: frames and actions so far), then "
                       r"carried by a recurrent updater (DMT) and read by the WM"),
    # 2026-11-25 (user): the min-I carried b on the OGBar SMT that holds c on training episodes (A4: FramePool input,
    # decoder d128 x 2 layers, K 8, 400 training episodes), batch-mixture I estimate (the shell game's "mix")
    "min_i_a4": dict(label=r"$P_{z\rightarrow\mathrm{future+reward}+\min\,I(H;Z)}$ (400 eps)", colour=MC["P_future"], ls=":", dc=None,
                     sg=None, og="ogv4_sd3fm_pa4infomix_s0",
                     desc=r"Z = an 8-d bottleneck of the OGBar $P_{z\rightarrow\mathrm{future+reward}}$ z (SMT with a small "
                          r"decoder, d 128 x 2 layers, predicting 8 steps blind; 400 training episodes), trained to keep "
                          r"predicting future and reward while minimising I(H; Z) (batch-mixture estimate), carried by DMT, "
                          r"read by a WM trained from scratch (200k x 128)"),
    "min_i_a4full": dict(label=r"$P_{z\rightarrow\mathrm{future+reward}+\min\,I(H;Z)}$ (4,500 eps)", colour=MC["P_future"],
                         dc=None, sg=None, og="ogv4_sd3fm_pa4fullinfomix_s0",
                         desc=r"as above, with the SMT, bottleneck and DMT trained on all 4,500 training episodes (the WM's data)"),
    # 2026-11-26 (user: "go reramp"): same SMT, min-I ramp redone with the reward-BCE watch floored at 1e-3 (it had
    # tripped on noise at stage 1, lambda* = lambda0), DMT 30k steps, WM 200k x 128
    "min_i_a4full_dot": dict(label=r"$P_{z\rightarrow\mathrm{future+reward}+\min\,I(H;Z)}$ (4,500 eps, first ramp)",
                             colour=MC["P_future"], ls=":", dc=None, sg=None, og="ogv4_sd3fm_pa4fullinfomix_s0",
                             desc=r"Z = an 8-d bottleneck of the OGBar SMT z (d 128 x 2 layers, K 8, 4,500 training "
                                  r"episodes), min I(H; Z) by batch mixture, carried by DMT, read by a WM (200k x 128); its "
                                  r"ramp stopped at the first lambda (reward check tripped on noise)"),
    "min_i_a4rr": dict(label=r"$P_{z\rightarrow\mathrm{future+reward}+\min\,I(H;Z)}$ (4,500 eps, re-ramped)",
                       colour=MC["P_future"], dc=None, sg=None, og="ogv4_sd3fm_pa4rrinfomix_s0",
                       desc=r"as above, with the ramp's reward check floored at BCE 1e-3 so it can compress further, and "
                            r"DMT trained 30k steps"),
    # 2026-11-26 (user: "yeah try that!"): ramp MSE tolerance 2 % -> 3 % (stages 2-3 cost only +2.5 % MSE at 1.7 / 1.0 nats)
    "min_i_a4rr_dot": dict(label=r"$P_{z\rightarrow\mathrm{future+reward}+\min\,I(H;Z)}$ (MSE tol 2 %)",
                           colour=MC["P_future"], ls=":", dc=None, sg=None, og="ogv4_sd3fm_pa4rrinfomix_s0",
                           desc=r"Z = an 8-d bottleneck of the OGBar SMT z (d 128 x 2 layers, K 8, 4,500 training "
                                r"episodes), min I(H; Z) by batch mixture, ramp stopped when the future-latent MSE rose 2 % "
                                r"(I 2.3 nats), carried by DMT (30k steps), read by a WM (200k x 128)"),
    "min_i_a4rr3": dict(label=r"$P_{z\rightarrow\mathrm{future+reward}+\min\,I(H;Z)}$ (MSE tol 3 %)",
                        colour=MC["P_future"], dc=None, sg=None, og="ogv4_sd3fm_pa4rr3infomix_s0",
                        desc=r"as above, ramp allowed a 3 % MSE rise"),
}
EXPERIMENTS = {
    "gen_h5_og": (["ctx", "ctxht", "kf", "reward_og", "min_i_best", "oracle_c"], "ctx_ctxht_kf_reward_mini_oraclec"),   # user 2026-12-02, CoM bar
    "gen_h5": (["ctx", "ctxht", "kf", "reward_p", "min_i_best"], "ctx_ctxht_kf_reward_mini"),   # user 2026-12-02
    "exp1": (["ctx", "ctxht"], "ctx_vs_ctxht"),          # H1: no memory vs the whole past
    "h2": (["ctx", "txt", "kf", "ctxht"], "ctx_txt_kf_ctxht"),   # H2: narration / key frames beat P_ctx, not P_ctx=h_t
    "inf_latent": (["ctx", "hist_p", "future", "reward_p", "states", "kl_ub", "mi_batch"],
                   "ctx_hist_future_reward_states_klub_mibatch"),   # user 2026-12-01 (talk, inference)
    "h2d": (["ctx", "txt", "kf", "ctxht", "dreamer"], "ctx_txt_kf_ctxht_dreamer"),   # user 2026-12-01: h2 + DreamerV3
    "gen_minI": (["reward_p", "kl_ub", "mi_batch"], "reward_klub_mibatch"),   # user 2026-12-01 (talk)
    "latent": (["ctx", "hist_p", "future", "reward_p", "states"], "ctx_hist_future_reward_states"),   # user 2026-11-30 (talk)
    "h2r": (["ctx", "txt", "kf"], "ctx_txt_kf"),         # recall only, cube-drawer + CoM bar (user 2026-11-17)
    "h3": (["ctx", "kf_cont", "kf_ft", "cont", "ft"], "ctx_kfstar_kfft_txtstar_txtft"),   # H3 (user 2026-11-17): * = 250k control
    "h3kf": (["ctx", "ctxht", "kf"], "ctx_ctxht_kf"),     # H3 key-frames side, so far (kf+ft / kf 250k still training)
    "h4": (["ctx", "ctxht", "future"], "ctx_ctxht_future"),
    "h4b": (["ctx", "ctxht", "future", "history"], "ctx_ctxht_future_history"),   # + P_z->history (user 2026-11-17)
    "h4c": (["ctx", "ctxht", "future", "history", "both"], "ctx_ctxht_future_history_both"),   # + both heads
    "h4r": (["ctx", "ctxht", "future", "reward"], "ctx_ctxht_future_reward"),   # + reward head (user 2026-11-18)
    "h4ft": (["ctx", "ctxht", "future", "ft_post", "ft_teacher"], "ctx_ctxht_future_ftpost_ftteacher"),   # fine-tuned SMT
    "h4ft2": (["ctx", "ctxht", "future", "ft_post", "history", "hist_ft_post"],
              "ctx_ctxht_future_ftpost_history_histftpost"),   # + P_z->history fine-tuned (posterior)   # H4 (user 2026-11-17): SMT memory = P_future
    "gen_hist": (["ctxht", "narr", "reward_p", "reward_ft", "hist_p", "hist_ft"],
                 "ctxht_narr_reward_rewardft_hist_histft"),   # user 2026-11-24: gen_mini without min I, + history
    "gen_states": (["ctx", "narr", "states"], "ctx_narr_states"),   # user 2026-11-24: P_states vs narration, P_ctx
    "rec_dc_reward": (["kf", "ctxht", "reward_p"], "kf_ctxht_reward"),   # user 2026-11-25, cube-drawer temporal recall
    "rec_og_a4rr3": (["kf", "ctxht", "min_i_a4rr_dot", "min_i_a4rr3"], "kf_ctxht_minia4rr_minia4rr3"),   # user 2026-11-26
    "gen_og_a4rr3": (["kf", "ctxht", "min_i_a4rr_dot", "min_i_a4rr3"], "kf_ctxht_minia4rr_minia4rr3"),
    "gen_og_a4rr": (["kf", "ctxht", "min_i_a4full_dot", "min_i_a4rr"], "kf_ctxht_minia4full_minia4rr"),   # user 2026-11-26
    "rec_og_a4rr": (["kf", "ctxht", "min_i_a4full_dot", "min_i_a4rr"], "kf_ctxht_minia4full_minia4rr"),   # user 2026-11-26
    "rec_og_a4full": (["kf", "ctxht", "min_i_a4", "min_i_a4full"], "kf_ctxht_minia4_minia4full"),   # user 2026-11-25
    "rec_og_a4": (["kf", "ctxht", "min_i_a4"], "kf_ctxht_minia4"),   # user 2026-11-25, OGBar temporal recall
    "gen_og": (["kf", "ctxht", "min_i_prelim", "ec_b"], "kf_ctxht_mini_ecb"),   # user 2026-11-24, OGBar
    "inf_sg": (["ctxht", "narr", "reward_p", "reward_ft", "min_i"], "ctxht_narr_reward_rewardft_mini"),   # user 2026-11-24
    "gen_mini": (["ctxht", "narr", "reward_p", "reward_ft", "min_i"], "ctxht_narr_reward_rewardft_mini"),   # user 2026-11-24, shell game
}


MODELS["kl_ub"] = dict(label=r"$P_{z\rightarrow\mathrm{future+reward}}$ + KL bottleneck", colour="#0091ff", dc=None,
                       sg=("sg04s_sd3fm_pbpost_s0", ""), og=None,
                       desc="8-d carried memory b, target = the future+reward memory squeezed through a KL-to-N(0,I) "
                            "bottleneck (the variational upper bound on I(H;B)), beta 0.001")
MODELS["mi_batch"] = dict(label=r"$P_{z\rightarrow\mathrm{future+reward}+\min\,I(H;Z)}$ (batch mixture)", colour="#ff9500",
                          dc=None, sg=("sg04s_sd3fm_pbinfomix_s0", ""), og=None,
                          desc="as the KL bottleneck + min I(H;B) estimated with the batch mixture (beta-TCVAE "
                               "minibatch estimate of q(b)), carried 8-d b")

# user 2026-12-02: the best non-privileged min-I carried memory per env, one legend entry (shell game: the CARRIED_B
# headline run; CoM bar: A4 recipe, 4,500 eps, re-ramped; no cube-drawer run)
MODELS["min_i_best"] = dict(label=r"$P_{z\rightarrow\mathrm{future+reward}+\min\,I(Z;H)}$", colour=MC["P_future"], dc=None,
                            sg=("sg04s_sd3fm_pbinfomog_s0", ""), og="ogv4_sd3fm_pa4rrinfomix_s0",
                            desc=r"Z = an 8-d bottleneck of $P_{z\rightarrow\mathrm{future+reward}}$'s z, trained to keep "
                                 r"predicting future and reward while minimising I(Z; H) (H = the history: frames and actions so "
                                 r"far), carried by a recurrent updater (DMT) and read by the WM (shell game: learned-mixture "
                                 r"estimate; CoM bar: batch-mixture estimate on the A4 SMT, 4,500 episodes, re-ramped)")

# user 2026-12-02: privileged reference on the CoM bar, the WM is GIVEN the true CoM (ORACLE2, docs/OGBAR_B_OBJECTIVE.md)
MODELS["oracle_c"] = dict(label=r"$P_{c}$ (privileged: true CoM given)", colour="#5a5a5a", dc=None, sg=None,
                          og="ogv4_sd3fm_oracle_cview_lift_s0",
                          desc="PRIVILEGED reference: the P_ctx recipe fine-tuned 50k steps (half the batches with a lift) "
                               "with the true CoM as its memory ([c_view, |c|] every frame); not a method")

# user 2026-12-02: P_z->future+reward on the CoM bar, NO min-I, evaluated on ANOTHER machine; only the summary numbers
# (mean tilt error, deg) were passed on: seen = training episodes 8.6 (median 4.6), unseen = eval5 21.2 (median 20.5).
# Drawn from og_ext (no per-episode CSV here); its unseen set (eval5) differs from the held-out 4500-4999 of the others.
MODELS["reward_og"] = dict(label=r"$P_{z\rightarrow\mathrm{future+reward}}$", colour="#C14D8A", dc=None, sg=None, og=None,
                           og_ext=dict(mae=(8.6, 21.2)),
                           desc=r"frozen SMT memory z trained to predict future frames and the reward, no min I(Z;H) "
                                r"(CoM bar: run and evaluated on another machine, summary numbers only; its unseen point is the "
                                r"eval5 set, not held-out episodes 4500-4999)")

MODELS["dreamer"] = dict(label="DreamerV3", colour="#5a5a5a", dc="dreamerv3_dcv3red_sd3dec", sg=None, og=None,
                         desc="DreamerV3 (12M RSSM), trained 150k steps x 8 streams x 256 frames with its state carried "
                              "(truncated BPTT); filters every real frame, then imagines; frames rendered by a decoder trained on its "
                              "frozen states to SD3 latents + the same SD3 VAE as the other models")

# Plain names for talks (user, 2026-11-30): plot scripts swap these in with --pres.
PRES_NAMES = {"ctx": "No memory", "ctxht": "History of observations", "txt": "VLM event annotation",
              "kf": "VLM events + keyframes", "states": "Latent memory: reconstruct VLM states",
              "hist_p": "Latent memory: reconstruct history", "future": "Latent memory: reconstruct future",
              "reward_p": "Latent memory: reconstruct future + rewards", "dreamer": "DreamerV3",
              "kl_ub": "Latent memory: reconstruct future + rewards + min I(Z;H) [upper bound]",
              "mi_batch": "Latent memory: reconstruct future + rewards + min I(Z;H) [batch estimation]"}
PRES_DESC = {"ctx": "sees only the last 8 frames", "ctxht": "sees every frame of the episode so far",
             "txt": "last 8 frames + a VLM-written list of the events so far",
             "kf": "as VLM event annotation, + one stored frame per event",
             "states": "last 8 frames + a 24-d memory carried from frame to frame, trained to match a VLM's belief over "
                       "24 hidden states it discovered (e.g. where the ball is)",
             "hist_p": "last 8 frames + one 512-d memory of every past frame, trained so the past frames can be "
                       "reconstructed from it alone",
             "future": "last 8 frames + one 512-d memory of every past frame, trained to predict all future frames",
             "reward_p": "as reconstruct future, + the per-frame ball reward",
             "dreamer": "recurrent world model whose memory is its carried state over every real frame (150k steps, "
                        "backprop through 256 frames); rendered through the same SD3 VAE as the others"}


def line_style(label):
    """Matplotlib fmt for a model's line: '+ft' models dotted (same colour as their parent), the rest solid."""
    for m in MODELS.values():
        if m["label"] == label:
            return "o" + m.get("ls", "-")
    return "o-"


def models_for(exp, pres=False):
    """[(key, label, colour, dc run, (sg run, suffix) or None, og run)] and the file suffix; pres=True uses PRES_NAMES."""
    keys, suffix = EXPERIMENTS[exp]
    return [(k, PRES_NAMES[k] if pres else MODELS[k]["label"], MODELS[k]["colour"], MODELS[k]["dc"], MODELS[k]["sg"], MODELS[k]["og"])
            for k in keys], suffix


def caption_models(exp, pres=False):
    keys, _ = EXPERIMENTS[exp]
    return " ".join(f"{PRES_NAMES[k] if pres else MODELS[k]['label']}: {PRES_DESC[k] if pres else MODELS[k]['desc']}." for k in keys)

# user 2026-12-02: the batch-mixture run named as "upper bound + Monte Carlo" (KL upper bound on I(Z;H) plus the
# minibatch Monte Carlo estimate of q(z)); same run as mi_batch, separate key so older figures keep their names
MODELS["mi_batch_mc"] = dict(MODELS["mi_batch"])
PRES_NAMES["kl_ub"] = PRES_NAMES["kl_ub"]
PRES_NAMES["mi_batch_mc"] = "Latent memory: reconstruct future + rewards + min I(Z;H) [upper bound + Monte Carlo]"
if "mi_batch" in PRES_DESC:
    PRES_DESC["mi_batch_mc"] = PRES_DESC["mi_batch"]
EXPERIMENTS["gen_ub_mc"] = (["kl_ub", "mi_batch_mc"], "klub_klub_mc")

EXPERIMENTS["inf_ub_mc"] = (["kl_ub", "mi_batch_mc"], "klub_klub_mc")   # user 2026-12-02: inference, 0 / 1 / 2 empty cups shown
EXPERIMENTS["inf_latent3"] = (["ctx", "hist_p", "future", "reward_p", "states", "kl_ub", "mi_batch_mc"],
                              "ctx_hist_future_reward_states_klub_klubmc")   # user 2026-12-02: 0 / 1 / 2 empty cups shown
