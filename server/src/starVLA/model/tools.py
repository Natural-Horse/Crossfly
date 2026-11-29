class Registry:
    def __init__(self):self._registry={}
    def register(self,name):
        def decorate(cls):self._registry[name]=cls;return cls
        return decorate
    def __getitem__(self,key):return self._registry[key]
FRAMEWORK_REGISTRY=Registry()
