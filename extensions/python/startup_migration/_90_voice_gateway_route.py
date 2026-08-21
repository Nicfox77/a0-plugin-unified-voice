from helpers.extension import Extension
from usr.plugins.unified_voice.helpers.routes import install_route_hooks


class VoiceGatewayRouteStartup(Extension):
    def execute(self, **kwargs):
        install_route_hooks()
