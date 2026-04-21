class Setting:
    def __init__(self, n_comp=None, max_iter=100, init=None, step=0.1, rho=1, info=True, converge=None):
        self.n_comp, self.max_iter, self.init, self.step = n_comp, max_iter, init, step
        self.rho, self.info, self.converge = rho, info, converge

    def get_max_iter(self):
        return self.max_iter

    def get_n_component(self):
        return self.n_comp

    def get_init(self):
        return self.init

    def get_rho(self):
        return self.rho

    def get_info(self):
        return self.info

    def get_converge(self):
        return self.converge

    def set_max_iter(self, max_iter):
        self.max_iter = max_iter

    def set_n_comp(self, n_comp):
        self.n_comp = n_comp

    def set_init(self, init_list):
        self.init = init_list

    def set_rho(self, rho):
        self.rho = rho

    def set_info(self, info):
        self.info = info

    def set_converge(self, converge):
        self.converge = converge

    def copy(self):
        return Setting(n_comp=self.n_comp, max_iter=self.max_iter,
                       init=self.init, rho=self.rho, converge=self.converge)
