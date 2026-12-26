//
//  UniGenControls.swift
//  GANs
//

import SwiftUI

/// Style, class and optional second class for the UniGen model.
struct UniGenControls: View {
    @Binding var vm: ViewModel
    
    private var config: UniGen.Config? { UniGen.Config.bundled }
    private var classes: [String] { config?.style_classes[vm.uniGenStyle] ?? [] }
    
    var body: some View {
        VStack(alignment: .center, spacing: 12) {
            Picker("Style", selection: $vm.uniGenStyle) {
                ForEach(config?.styles ?? [], id: \.self) { Text(UniGen.title(forStyle: $0)).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            
            HStack(alignment: .top) {
                captioned("Class") {
                    Picker("Class", selection: $vm.uniGenClass) {
                        ForEach(classes, id: \.self) { Text($0.capitalized).tag($0) }
                    }
                }
                
                captioned("Mix with") {
                    Picker("Mix with", selection: $vm.uniGenMix) {
                        Text("Nothing").tag(String?.none)
                        ForEach(classes.filter { $0 != vm.uniGenClass }, id: \.self) {
                            Text($0.capitalized).tag(String?.some($0))
                        }
                    }
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
        }
        .fontDesign(.rounded)
        .padding(.horizontal)
        .disabled(vm.isBusy)
        .onChange(of: vm.uniGenStyle) {
            if !classes.contains(vm.uniGenClass) { vm.uniGenClass = classes.first ?? "" }
            if let mix = vm.uniGenMix, !classes.contains(mix) { vm.uniGenMix = nil }
        }
        .onChange(of: vm.uniGenClass) {
            if vm.uniGenMix == vm.uniGenClass { vm.uniGenMix = nil }
        }
    }
    
    /// iOS hides a menu picker's own label outside a Form, so show it above.
    private func captioned(_ title: LocalizedStringKey, @ViewBuilder picker: () -> some View) -> some View {
        VStack(spacing: 2) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)
                .accessibilityHidden(true)
            picker()
        }
        .frame(maxWidth: .infinity)
    }
}
