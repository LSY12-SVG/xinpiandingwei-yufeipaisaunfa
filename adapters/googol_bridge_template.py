"""Vendor SDK binding template for GNC-008-G41-G2V01.

Replace each method body with calls from the exact SDK delivered with the
controller. These names are SafeVisionTwin's bridge API, not guessed GNC SDK
function names.
"""


class VendorSdkBridge:
    def configure(self, configuration):
        self.configuration = configuration

    def _missing(self):
        raise RuntimeError("gnc_vendor_sdk_binding_not_implemented")

    def connect(self): self._missing()
    def disconnect(self): self._missing()
    def controller_status(self): self._missing()
    def read_axis_state(self, axis_id): self._missing()
    def move_group(self, commands): self._missing()
    def stop_all(self, immediate=False): self._missing()
    def servo(self, axis_id, enabled): self._missing()
    def clear_alarm(self, axis_ids): self._missing()
    def home_axes(self, axis_ids, synchronized=False): self._missing()
    def configure_position_trigger(self, axis_id, position, camera_output, light_output): self._missing()
    def read_inputs(self, addresses): self._missing()
    def read_outputs(self, addresses): self._missing()
    def write_output(self, address, value): self._missing()
