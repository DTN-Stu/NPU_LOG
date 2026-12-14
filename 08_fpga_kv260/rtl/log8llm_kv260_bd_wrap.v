`timescale 1ns/1ps

// =============================================================================
// Module: log8llm_kv260_bd_wrap.v
// Description: Pure Verilog-2001 wrapper for Vivado IP Integrator Block Design
//   (`create_bd_cell -type module`). Exposes AXI4-Lite Slave CSR, 128-bit AXI4
//   Full Master DMA, clock, active-low reset, and completion IRQ.
// =============================================================================
module log8llm_kv260_bd_wrap #(
    parameter integer AXI_ADDR_W = 40,
    parameter integer AXI_DATA_W = 128,
    parameter integer AXI_ID_W   = 4
)(
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi_csr:m_axi_dram, ASSOCIATED_RESET aresetn" *)
    input  wire                        aclk,

    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire                        aresetn,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr AWADDR" *)
    (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4LITE, DATA_WIDTH 32, ADDR_WIDTH 12, READ_WRITE_MODE READ_WRITE" *)
    input  wire [11:0]                 s_axi_csr_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr AWPROT" *)
    input  wire [2:0]                  s_axi_csr_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr AWVALID" *)
    input  wire                        s_axi_csr_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr AWREADY" *)
    output wire                        s_axi_csr_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr WDATA" *)
    input  wire [31:0]                 s_axi_csr_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr WSTRB" *)
    input  wire [3:0]                  s_axi_csr_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr WVALID" *)
    input  wire                        s_axi_csr_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr WREADY" *)
    output wire                        s_axi_csr_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr BRESP" *)
    output wire [1:0]                  s_axi_csr_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr BVALID" *)
    output wire                        s_axi_csr_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr BREADY" *)
    input  wire                        s_axi_csr_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr ARADDR" *)
    input  wire [11:0]                 s_axi_csr_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr ARPROT" *)
    input  wire [2:0]                  s_axi_csr_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr ARVALID" *)
    input  wire                        s_axi_csr_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr ARREADY" *)
    output wire                        s_axi_csr_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr RDATA" *)
    output wire [31:0]                 s_axi_csr_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr RRESP" *)
    output wire [1:0]                  s_axi_csr_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr RVALID" *)
    output wire                        s_axi_csr_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_csr RREADY" *)
    input  wire                        s_axi_csr_rready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram AWID" *)
    (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4, DATA_WIDTH 128, ADDR_WIDTH 40, ID_WIDTH 4, MAX_BURST_LENGTH 4, SUPPORTS_NARROW_BURST 0, READ_WRITE_MODE READ_WRITE" *)
    output wire [AXI_ID_W-1:0]         m_axi_dram_awid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram AWADDR" *)
    output wire [AXI_ADDR_W-1:0]       m_axi_dram_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram AWLEN" *)
    output wire [7:0]                  m_axi_dram_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram AWSIZE" *)
    output wire [2:0]                  m_axi_dram_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram AWBURST" *)
    output wire [1:0]                  m_axi_dram_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram AWLOCK" *)
    output wire                        m_axi_dram_awlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram AWCACHE" *)
    output wire [3:0]                  m_axi_dram_awcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram AWPROT" *)
    output wire [2:0]                  m_axi_dram_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram AWQOS" *)
    output wire [3:0]                  m_axi_dram_awqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram AWVALID" *)
    output wire                        m_axi_dram_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram AWREADY" *)
    input  wire                        m_axi_dram_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram WDATA" *)
    output wire [AXI_DATA_W-1:0]       m_axi_dram_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram WSTRB" *)
    output wire [AXI_DATA_W/8-1:0]     m_axi_dram_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram WLAST" *)
    output wire                        m_axi_dram_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram WVALID" *)
    output wire                        m_axi_dram_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram WREADY" *)
    input  wire                        m_axi_dram_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram BID" *)
    input  wire [AXI_ID_W-1:0]         m_axi_dram_bid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram BRESP" *)
    input  wire [1:0]                  m_axi_dram_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram BVALID" *)
    input  wire                        m_axi_dram_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram BREADY" *)
    output wire                        m_axi_dram_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram ARID" *)
    output wire [AXI_ID_W-1:0]         m_axi_dram_arid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram ARADDR" *)
    output wire [AXI_ADDR_W-1:0]       m_axi_dram_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram ARLEN" *)
    output wire [7:0]                  m_axi_dram_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram ARSIZE" *)
    output wire [2:0]                  m_axi_dram_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram ARBURST" *)
    output wire [1:0]                  m_axi_dram_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram ARLOCK" *)
    output wire                        m_axi_dram_arlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram ARCACHE" *)
    output wire [3:0]                  m_axi_dram_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram ARPROT" *)
    output wire [2:0]                  m_axi_dram_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram ARQOS" *)
    output wire [3:0]                  m_axi_dram_arqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram ARVALID" *)
    output wire                        m_axi_dram_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram ARREADY" *)
    input  wire                        m_axi_dram_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram RID" *)
    input  wire [AXI_ID_W-1:0]         m_axi_dram_rid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram RDATA" *)
    input  wire [AXI_DATA_W-1:0]       m_axi_dram_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram RRESP" *)
    input  wire [1:0]                  m_axi_dram_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram RLAST" *)
    input  wire                        m_axi_dram_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram RVALID" *)
    input  wire                        m_axi_dram_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_dram RREADY" *)
    output wire                        m_axi_dram_rready,

    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq_done INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output wire                        irq_done
);

    log8llm_kv260_axi_wrap #(
        .AXI_ADDR_W (AXI_ADDR_W),
        .AXI_DATA_W (AXI_DATA_W),
        .AXI_ID_W   (AXI_ID_W)
    ) u_axi_wrap (
        .aclk               (aclk),
        .aresetn            (aresetn),
        .s_axi_csr_awaddr   (s_axi_csr_awaddr),
        .s_axi_csr_awprot   (s_axi_csr_awprot),
        .s_axi_csr_awvalid  (s_axi_csr_awvalid),
        .s_axi_csr_awready  (s_axi_csr_awready),
        .s_axi_csr_wdata    (s_axi_csr_wdata),
        .s_axi_csr_wstrb    (s_axi_csr_wstrb),
        .s_axi_csr_wvalid   (s_axi_csr_wvalid),
        .s_axi_csr_wready   (s_axi_csr_wready),
        .s_axi_csr_bresp    (s_axi_csr_bresp),
        .s_axi_csr_bvalid   (s_axi_csr_bvalid),
        .s_axi_csr_bready   (s_axi_csr_bready),
        .s_axi_csr_araddr   (s_axi_csr_araddr),
        .s_axi_csr_arprot   (s_axi_csr_arprot),
        .s_axi_csr_arvalid  (s_axi_csr_arvalid),
        .s_axi_csr_arready  (s_axi_csr_arready),
        .s_axi_csr_rdata    (s_axi_csr_rdata),
        .s_axi_csr_rresp    (s_axi_csr_rresp),
        .s_axi_csr_rvalid   (s_axi_csr_rvalid),
        .s_axi_csr_rready   (s_axi_csr_rready),
        .m_axi_dram_awid    (m_axi_dram_awid),
        .m_axi_dram_awaddr  (m_axi_dram_awaddr),
        .m_axi_dram_awlen   (m_axi_dram_awlen),
        .m_axi_dram_awsize  (m_axi_dram_awsize),
        .m_axi_dram_awburst (m_axi_dram_awburst),
        .m_axi_dram_awlock  (m_axi_dram_awlock),
        .m_axi_dram_awcache (m_axi_dram_awcache),
        .m_axi_dram_awprot  (m_axi_dram_awprot),
        .m_axi_dram_awqos   (m_axi_dram_awqos),
        .m_axi_dram_awvalid (m_axi_dram_awvalid),
        .m_axi_dram_awready (m_axi_dram_awready),
        .m_axi_dram_wdata   (m_axi_dram_wdata),
        .m_axi_dram_wstrb   (m_axi_dram_wstrb),
        .m_axi_dram_wlast   (m_axi_dram_wlast),
        .m_axi_dram_wvalid  (m_axi_dram_wvalid),
        .m_axi_dram_wready  (m_axi_dram_wready),
        .m_axi_dram_bid     (m_axi_dram_bid),
        .m_axi_dram_bresp   (m_axi_dram_bresp),
        .m_axi_dram_bvalid  (m_axi_dram_bvalid),
        .m_axi_dram_bready  (m_axi_dram_bready),
        .m_axi_dram_arid    (m_axi_dram_arid),
        .m_axi_dram_araddr  (m_axi_dram_araddr),
        .m_axi_dram_arlen   (m_axi_dram_arlen),
        .m_axi_dram_arsize  (m_axi_dram_arsize),
        .m_axi_dram_arburst (m_axi_dram_arburst),
        .m_axi_dram_arlock  (m_axi_dram_arlock),
        .m_axi_dram_arcache (m_axi_dram_arcache),
        .m_axi_dram_arprot  (m_axi_dram_arprot),
        .m_axi_dram_arqos   (m_axi_dram_arqos),
        .m_axi_dram_arvalid (m_axi_dram_arvalid),
        .m_axi_dram_arready (m_axi_dram_arready),
        .m_axi_dram_rid     (m_axi_dram_rid),
        .m_axi_dram_rdata   (m_axi_dram_rdata),
        .m_axi_dram_rresp   (m_axi_dram_rresp),
        .m_axi_dram_rlast   (m_axi_dram_rlast),
        .m_axi_dram_rvalid  (m_axi_dram_rvalid),
        .m_axi_dram_rready  (m_axi_dram_rready),
        .irq_done           (irq_done)
    );

endmodule
