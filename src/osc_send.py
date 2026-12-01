from pythonosc import udp_client

class OSC_Sender():
    def __init__(self, address="127.0.0.1", port = 9010):
        self.address = address
        self.port = port
        self.client = udp_client.SimpleUDPClient(address,port)
    def send_message(self, tag, msg):
        if tag[0] != "/":
            print("all tags need to start with a / ")
            return
        self.client.send_message(tag, msg)

if __name__ == "__main__":
    osc_send = OSC_Sender()
    while True:
        for i in range(10):
            osc_send.send_message("/centroid", i)
    