"""Multi-teacher imitation for the LION generalist (arm A2, and A3's start).

DAgger-style (Ross, Gordon & Bagnell 2011), with the student acting from the
first round:
  1. the STUDENT runs episodes on every training function (balanced seeds);
  2. every observation it met is labelled with what THAT function's teacher
     would do there (uescmaes_rl.teachers);
  3. the labelled data are added to the pool, and the student is trained on
     the whole pool by supervised learning;
  4. repeat.
Because the student chooses where the episodes go, it learns the teachers'
answers in the states it will actually reach -- including the ones a teacher
itself never visits.  The student is never told the function: to match
different teachers it has to recognise them from its observations.

The loss: squared distance between the student's mean action tanh(mu) and
the teacher's, in the [-1, 1] coordinates the policy acts in, plus
cross-entropy to the teacher's categorical choices.  Every function weighs the
same, however many decisions its episodes have.  Only the policy (trunk, mean
and categorical heads) is trained; the value head and noise widths are left to
PPO (A3).
"""

from __future__ import annotations

import numpy as np

from uescmaes_rl.policy_net import tf


class ImitationLearner:
    def __init__(self, net, lr=1e-3, cat_weight=1.0, max_grad_norm=1.0, seed=0):
        self.net = net
        self.opt = tf.keras.optimizers.Adam(learning_rate=lr, epsilon=1e-5)
        self.cat_weight = float(cat_weight)
        self.max_grad_norm = float(max_grad_norm)
        self.rng = np.random.default_rng(seed)
        self.vars = list(net.trunk.trainable_variables)
        if net.mu is not None:
            self.vars += list(net.mu.trainable_variables)
        for h in net.cat_heads:
            self.vars += list(h.trainable_variables)
        self.opt.build(self.vars)
        n_heads = len(net.logit_sizes)
        self._step = tf.function(self._step, autograph=False, input_signature=[
            tf.TensorSpec((None, net.obs_dim), tf.float32),
            tf.TensorSpec((None, net.n_continuous), tf.float32),
            tf.TensorSpec((None, n_heads), tf.int64),
            tf.TensorSpec((None,), tf.float32)])

    def _losses(self, obs, zt, ct, w):
        mu, _, logits, _ = self.net(obs, training=True)
        lc = tf.reduce_sum(tf.square(tf.tanh(mu) - zt), axis=-1)
        lk = tf.zeros_like(lc)
        for i, lg in enumerate(logits):
            lk += tf.nn.sparse_softmax_cross_entropy_with_logits(labels=ct[:, i], logits=lg)
        ws = tf.reduce_sum(w)
        return tf.reduce_sum(w * lc) / ws, tf.reduce_sum(w * lk) / ws

    def _step(self, obs, zt, ct, w):
        with tf.GradientTape() as tape:
            lc, lk = self._losses(obs, zt, ct, w)
            loss = lc + self.cat_weight * lk
        grads = tape.gradient(loss, self.vars)
        grads, _ = tf.clip_by_global_norm(grads, self.max_grad_norm)
        self.opt.apply_gradients(zip(grads, self.vars))
        return lc, lk

    def fit(self, obs, zt, ct, fn, epochs=8, batch=256):
        """Supervised passes over the pool.  Sample weights make every function
        count equally.  Returns the mean continuous / categorical losses of the
        last epoch."""
        obs = np.asarray(obs, np.float32)
        zt = np.asarray(zt, np.float32)
        ct = np.asarray(ct, np.int64).reshape(len(obs), len(self.net.logit_sizes))
        fn = np.asarray(fn)
        counts = {f: int((fn == f).sum()) for f in np.unique(fn)}
        w = np.array([len(fn) / (len(counts) * counts[f]) for f in fn], np.float32)
        idx = np.arange(len(obs))
        last = (np.nan, np.nan)
        for _ in range(int(epochs)):
            self.rng.shuffle(idx)
            lcs, lks, ns = [], [], []
            for s in range(0, len(idx), batch):
                b = idx[s:s + batch]
                lc, lk = self._step(obs[b], zt[b], ct[b], w[b])
                lcs.append(float(lc)); lks.append(float(lk)); ns.append(len(b))
            last = (float(np.average(lcs, weights=ns)), float(np.average(lks, weights=ns)))
        return last

    def per_function_error(self, obs, zt, ct, fn):
        """Mean squared action distance and categorical agreement, by function,
        WITHOUT training -- on fresh data this is the DAgger on-policy error."""
        obs = np.asarray(obs, np.float32)
        mu, _, logits, _ = self.net(obs, training=False)
        d = np.sum((np.tanh(mu.numpy()) - np.asarray(zt)) ** 2, axis=-1)
        agree = np.ones(len(obs))
        if logits:
            ct = np.asarray(ct).reshape(len(obs), len(logits))
            agree = np.mean(np.stack([np.argmax(lg.numpy(), -1) == ct[:, i]
                                      for i, lg in enumerate(logits)], -1), -1)
        fn = np.asarray(fn)
        return {int(f): dict(sq=float(d[fn == f].mean()), cat_agree=float(agree[fn == f].mean()),
                             n=int((fn == f).sum())) for f in np.unique(fn)}
